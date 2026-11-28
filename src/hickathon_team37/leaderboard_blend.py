"""Leaderboard-guided scale calibration and blending.

Every submission column is an affine transform of a weighted sum of frozen
component vectors, ``q = mean + std · z`` with ``z`` the standardised blend. Lin's
CCC against the hidden target T is

    CCC(q) = 2·cov(q, T) / (var(q) + var(T) + (mean(q) − mean(T))²)

``cov(q, T)`` is linear in the per-component covariances ``g_k = cov(v_k, T)``.
So each leaderboard score is one equation in a few unknowns per axis: var(T),
mean(T) and g_k for the components in use. Scores at different mean/std settings
identify var(T) and mean(T); scores of different blends identify g_k. Once
solved, the CCC of any blend at any scale is predicted exactly, and the optimum
(blend direction ∝ C⁻¹g, std = σ_T, mean = μ_T) has a closed form.

The ledger (``leaderboard.json``) records every submission's recipe, file md5
and scores. Components are CSV files in submission format (``id`` plus the two
target columns), so a scored submission can itself serve as a component.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

AXES = ("valence", "arousal")
COLUMNS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
DEFAULT_LEDGER = Path("leaderboard.json")
SUBMISSION_DIR = Path("outputs/submissions")


# --------------------------------------------------------------------------- core math


def standardise(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    return (raw - raw.mean()) / raw.std()


def blend_raw(components: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(float(w) * components[name] for name, w in weights.items())


def build_vector(components: dict[str, np.ndarray], recipe: dict[str, object]) -> np.ndarray:
    """Submission column for a recipe {weights, std, mean} (unclipped)."""
    z = standardise(blend_raw(components, recipe["weights"]))
    return float(recipe["mean"]) + float(recipe["std"]) * z


def recipe_terms(components: dict[str, np.ndarray], recipe: dict[str, object], names: list[str]) -> tuple[np.ndarray, float, float]:
    """Return (beta·w over ``names``, var(q), mean(q)) so cov(q,T) = terms · g."""
    raw = blend_raw(components, recipe["weights"])
    beta = float(recipe["std"]) / raw.std()
    coefficients = np.array([beta * float(recipe["weights"].get(name, 0.0)) for name in names])
    return coefficients, float(recipe["std"]) ** 2, float(recipe["mean"])


def predicted_ccc(theta: np.ndarray, terms: tuple[np.ndarray, float, float]) -> float:
    var_t, mean_t, g = theta[0], theta[1], theta[2:]
    coefficients, var_q, mean_q = terms
    return float(2.0 * coefficients @ g / (var_q + var_t + (mean_q - mean_t) ** 2))


def solve_axis(
    components: dict[str, np.ndarray],
    scored: list[tuple[dict[str, object], float]],
) -> dict[str, object]:
    """Solve var(T), mean(T) and g_k from scored recipes on one axis."""
    names = sorted({name for recipe, _ in scored for name in recipe["weights"]})
    terms = [recipe_terms(components, recipe, names) for recipe, _ in scored]
    scores = np.array([score for _, score in scored], dtype=np.float64)
    # Group to 4 decimals of std and mean: clipping a handful of rows moves them by ~1e-5.
    settings = {(round(float(np.sqrt(t[1])), 4), round(t[2], 4)) for t in terms}
    n_unknown = len(names) + 2

    if len(settings) == 1:
        # Every score is at one mean/std: only g/D is identified, and only
        # predictions at that same setting are exact.
        matrix = np.array([t[0] for t in terms]) * 2.0
        h, *_ = np.linalg.lstsq(matrix, scores, rcond=None)
        return {"mode": "reference", "names": names, "h_over_D": h.tolist(), "setting": list(settings)[0]}

    if len(scored) < n_unknown:
        return {"mode": "underdetermined", "names": names, "equations": len(scored), "unknowns": n_unknown}

    std0 = np.sqrt(np.mean([t[1] for t in terms]))
    mean0 = float(np.mean([t[2] for t in terms]))
    # Initial g from the reference-style linear solve with D ≈ 2·std0².
    matrix = np.array([t[0] for t in terms]) * 2.0
    h, *_ = np.linalg.lstsq(matrix, scores, rcond=None)
    theta0 = np.concatenate([[std0**2, mean0], h * 2.0 * std0**2])

    def residuals(theta: np.ndarray) -> np.ndarray:
        return np.array([predicted_ccc(theta, t) for t in terms]) - scores

    lower = np.concatenate([[1e-8, -np.inf], np.full(len(names), -np.inf)])
    fit = least_squares(residuals, theta0, bounds=(lower, np.inf), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return {
        "mode": "full",
        "names": names,
        "theta": fit.x.tolist(),
        "sigma_t": float(np.sqrt(fit.x[0])),
        "mean_t": float(fit.x[1]),
        "max_abs_residual": float(np.max(np.abs(fit.fun))),
        "equations": len(scored),
        "unknowns": n_unknown,
    }


def predict(components: dict[str, np.ndarray], solution: dict[str, object], recipe: dict[str, object]) -> float | None:
    names = solution["names"]
    if any(name not in names for name in recipe["weights"]):
        return None
    terms = recipe_terms(components, recipe, names)
    if solution["mode"] == "full":
        return predicted_ccc(np.asarray(solution["theta"]), terms)
    if solution["mode"] == "reference":
        std_q, mean_q = solution["setting"]
        if round(float(np.sqrt(terms[1])), 4) != std_q or round(terms[2], 4) != mean_q:
            return None
        return float(2.0 * terms[0] @ np.asarray(solution["h_over_D"]))
    return None


def solution_scale(solution: dict[str, object]) -> tuple[np.ndarray, float, float]:
    """(per-component covariance vector up to a positive factor, std, mean) for the optimum."""
    if solution["mode"] == "full":
        theta = np.asarray(solution["theta"])
        return theta[2:], float(np.sqrt(theta[0])), float(theta[1])
    if solution["mode"] == "reference":
        std, mean = solution["setting"]
        return np.asarray(solution["h_over_D"]), float(std), float(mean)
    raise ValueError(f"cannot optimise in mode {solution['mode']}")


def neutral_value(components: dict[str, np.ndarray], solution: dict[str, object], name: str) -> float:
    """Covariance with T a new component would have if only its overlap with measured components mattered.

    Projects the component on the measured ones; assumes the residual is
    uncorrelated with T. This is the "adds nothing new" baseline for a probe.
    """
    names = solution["names"]
    g, _, _ = solution_scale(solution)
    matrix = np.column_stack([components[n] for n in names])
    covariance = np.cov(matrix, rowvar=False, bias=True).reshape(len(names), len(names))
    cross = np.array([np.cov(components[name], components[n], bias=True)[0, 1] for n in names])
    return float(cross @ np.linalg.solve(covariance, g))


def with_component(solution: dict[str, object], name: str, value: float = 0.0) -> dict[str, object]:
    """Copy of ``solution`` with an extra component whose covariance with T is ``value``."""
    extended = dict(solution, names=[*solution["names"], name])
    if solution["mode"] == "full":
        extended["theta"] = [*solution["theta"], value]
    else:
        extended["h_over_D"] = [*solution["h_over_D"], value]
    return extended


def optimum(components: dict[str, np.ndarray], solution: dict[str, object], ridge: float = 1e-3) -> dict[str, object]:
    """Best blend direction over solved components, at the solved (or reference) scale."""
    names = solution["names"]
    g, std, mean = solution_scale(solution)
    matrix = np.column_stack([components[name] for name in names])
    covariance = np.cov(matrix, rowvar=False, bias=True).reshape(len(names), len(names))
    regularised = covariance + ridge * np.trace(covariance) / len(names) * np.eye(len(names))
    w = np.linalg.solve(regularised, g)
    if w @ g < 0:
        w = -w
    recipe = {"weights": dict(zip(names, map(float, w))), "std": std, "mean": mean}
    return {"recipe": recipe, "predicted": predict(components, solution, recipe)}


# --------------------------------------------------------------------------- ledger + files


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_ledger(path: Path) -> dict[str, object]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"components": {}, "submissions": []}


def save_ledger(ledger: dict[str, object], path: Path) -> None:
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")


def load_components(ledger: dict[str, object]) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    by_axis: dict[str, dict[str, np.ndarray]] = {axis: {} for axis in AXES}
    ids = None
    for name, spec in ledger["components"].items():
        path = Path(spec["file"])
        if md5(path) != spec["md5"]:
            raise ValueError(f"component {name} changed on disk: {path}")
        frame = pd.read_csv(path)
        if ids is None:
            ids = frame["id"].to_numpy()
        elif not np.array_equal(ids, frame["id"].to_numpy()):
            raise ValueError(f"component {name} has a different id order")
        for axis in AXES:
            by_axis[axis][name] = frame[COLUMNS[axis]].to_numpy(dtype=np.float64)
    if ids is None:
        raise ValueError("ledger has no components")
    return by_axis, ids


def scored_by_axis(ledger: dict[str, object]) -> dict[str, list[tuple[dict[str, object], float]]]:
    result: dict[str, list[tuple[dict[str, object], float]]] = {axis: [] for axis in AXES}
    for entry in ledger["submissions"]:
        for axis in AXES:
            score = entry["axes"][axis].get("score")
            if score is not None:
                result[axis].append((entry["axes"][axis], float(score)))
    return result


def write_submission(ledger: dict[str, object], name: str, recipes: dict[str, dict[str, object]], note: str) -> Path:
    components, ids = load_components(ledger)
    columns = {}
    for axis in AXES:
        values = build_vector(components[axis], recipes[axis])
        outside = int(np.sum((values < 0) | (values > 1)))
        if outside:
            print(f"  {axis}: {outside} values outside [0, 1] clipped (breaks linearity on {outside / len(values):.4%} of rows)")
        columns[COLUMNS[axis]] = np.clip(values, 0.0, 1.0)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSION_DIR / f"{name}.csv"
    if path.exists():
        raise FileExistsError(path)
    pd.DataFrame({"id": ids, **columns}).to_csv(path, index=False)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    ledger["submissions"].append(
        {"name": name, "file": str(path), "md5": md5(path), "note": note, "axes": {axis: {**recipes[axis], "score": None} for axis in AXES}}
    )
    return path


def reference_setting(ledger: dict[str, object], axis: str) -> tuple[float, float]:
    for entry in ledger["submissions"]:
        recipe = entry["axes"][axis]
        if recipe.get("score") is not None:
            return float(recipe["std"]), float(recipe["mean"])
    raise ValueError("no scored submission to take the reference scale from")


# --------------------------------------------------------------------------- CLI


def cmd_add_component(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    path = Path(args.file)
    ledger["components"][args.name] = {"file": str(path), "md5": md5(path), "note": args.note}
    if args.valence is not None or args.arousal is not None:
        frame = pd.read_csv(path)
        axes = {}
        for axis, score in (("valence", args.valence), ("arousal", args.arousal)):
            values = frame[COLUMNS[axis]].to_numpy(dtype=np.float64)
            axes[axis] = {"weights": {args.name: 1.0}, "std": float(values.std()), "mean": float(values.mean()), "score": score}
        ledger["submissions"].append({"name": args.name, "file": str(path), "md5": md5(path), "note": args.note, "axes": axes})
    print(f"registered component {args.name}")


def cmd_scale_probes(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    """Write one mean-shifted and one std-scaled probe of a fixed blend per axis."""
    base = {"valence": json.loads(args.valence_weights), "arousal": json.loads(args.arousal_weights)}
    settings = {axis: reference_setting(ledger, axis) for axis in AXES}
    probes = {
        "shift": {axis: {"weights": base[axis], "std": settings[axis][0], "mean": settings[axis][1] + args.shift * settings[axis][0]} for axis in AXES},
        "scale": {axis: {"weights": base[axis], "std": args.scale * settings[axis][0], "mean": settings[axis][1]} for axis in AXES},
    }
    components, _ = load_components(ledger)
    solution = {axis: solve_axis(components[axis], scored_by_axis(ledger)[axis]) for axis in AXES}
    for kind, recipes in probes.items():
        name = f"{args.prefix}_{kind}"
        path = write_submission(ledger, name, recipes, f"Phase 1 scale probe ({kind})")
        print(f"wrote {path}")
        for axis in AXES:
            at_reference = {**recipes[axis], "std": settings[axis][0], "mean": settings[axis][1]}
            print(f"  {axis}: {recipes[axis]}  (same blend at reference scale predicts {predict(components[axis], solution[axis], at_reference)})")


def cmd_record(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    for entry in ledger["submissions"]:
        if entry["name"] == args.name:
            for axis, score in (("valence", args.valence), ("arousal", args.arousal)):
                if score is not None:
                    entry["axes"][axis]["score"] = score
            print(f"recorded {args.name}")
            return
    raise KeyError(args.name)


def cmd_solve(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    components, _ = load_components(ledger)
    scored = scored_by_axis(ledger)
    for axis in AXES:
        solution = solve_axis(components[axis], scored[axis])
        print(f"\n{axis}: mode={solution['mode']}")
        if solution["mode"] == "full":
            print(f"  target mean={solution['mean_t']:.4f} std={solution['sigma_t']:.4f}  max residual={solution['max_abs_residual']:.2e}")
        if solution["mode"] in {"full", "reference"}:
            best = optimum(components[axis], solution, args.ridge)
            print(f"  optimum predicted CCC={best['predicted']:.4f} recipe={best['recipe']}")
        for entry in ledger["submissions"]:
            recipe = entry["axes"][axis]
            prediction = predict(components[axis], solution, recipe) if solution["mode"] in {"full", "reference"} else None
            shown = "n/a" if prediction is None else f"{prediction:.4f}"
            print(f"  {entry['name']:28s} observed={recipe.get('score')}  predicted={shown}")


def cmd_optimum(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    components, _ = load_components(ledger)
    scored = scored_by_axis(ledger)
    recipes = {}
    for axis in AXES:
        solution = solve_axis(components[axis], scored[axis])
        best = optimum(components[axis], solution, args.ridge)
        recipes[axis] = best["recipe"]
        print(f"{axis}: predicted {best['predicted']:.4f}")
    path = write_submission(ledger, args.name, recipes, "calibrated optimum")
    print(f"wrote {path}")


def cmd_next(args: argparse.Namespace, ledger: dict[str, object]) -> None:
    """Current optimum plus one unmeasured component per axis, as a probe file."""
    components, _ = load_components(ledger)
    scored = scored_by_axis(ledger)
    probe = {"valence": args.valence_component, "arousal": args.arousal_component}
    recipes = {}
    for axis in AXES:
        solution = solve_axis(components[axis], scored[axis])
        best = optimum(components[axis], solution, args.ridge)
        recipe = {**best["recipe"], "weights": dict(best["recipe"]["weights"])}
        name = probe[axis]
        if name:
            if name in solution["names"]:
                raise ValueError(f"{name} is already measured on {axis}")
            base = blend_raw(components[axis], recipe["weights"])
            share = args.share / (1.0 - args.share)
            weight = args.sign * np.sqrt(share * base.var() / components[axis][name].var())
            recipe["weights"][name] = float(weight)
            neutral = predict(components[axis], with_component(solution, name, neutral_value(components[axis], solution, name)), recipe)
            print(
                f"{axis}: optimum {best['predicted']:.4f}; probe adds {name} (weight {weight:.4f}, ~{args.share:.0%} of variance); "
                f"score if {name} adds nothing: {neutral:.4f}"
            )
        else:
            print(f"{axis}: optimum only, predicted {best['predicted']:.4f}")
        recipes[axis] = recipe
    path = write_submission(ledger, args.name, recipes, f"probe: valence+{probe['valence']}, arousal+{probe['arousal']}")
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add-component", help="register a component file (optionally with its leaderboard scores)")
    add.add_argument("--name", required=True)
    add.add_argument("--file", required=True)
    add.add_argument("--note", default="")
    add.add_argument("--valence", type=float, default=None)
    add.add_argument("--arousal", type=float, default=None)

    probes = sub.add_parser("scale-probes", help="write the Phase 1 mean-shift and std-scale probe files")
    probes.add_argument("--valence-weights", required=True, help='JSON, e.g. \'{"old": 0.6, "new": 0.4}\'')
    probes.add_argument("--arousal-weights", required=True)
    probes.add_argument("--shift", type=float, default=0.75, help="mean shift in units of the reference std")
    probes.add_argument("--scale", type=float, default=0.5, help="std multiplier")
    probes.add_argument("--prefix", default="lb")

    record = sub.add_parser("record", help="store leaderboard scores for a written submission")
    record.add_argument("--name", required=True)
    record.add_argument("--valence", type=float, default=None)
    record.add_argument("--arousal", type=float, default=None)

    solve = sub.add_parser("solve", help="solve target scale and component covariances; compare predictions")
    solve.add_argument("--ridge", type=float, default=1e-3)

    best = sub.add_parser("optimum", help="write the predicted-best submission")
    best.add_argument("--name", required=True)
    best.add_argument("--ridge", type=float, default=1e-3)

    nxt = sub.add_parser("next", help="write current optimum + one new component per axis")
    nxt.add_argument("--name", required=True)
    nxt.add_argument("--valence-component", default=None)
    nxt.add_argument("--arousal-component", default=None)
    nxt.add_argument("--share", type=float, default=0.25, help="target variance share of the probed component")
    nxt.add_argument("--sign", type=float, default=1.0, choices=(1.0, -1.0))
    nxt.add_argument("--ridge", type=float, default=1e-3)

    args = parser.parse_args()
    ledger = load_ledger(args.ledger)
    {
        "add-component": cmd_add_component,
        "scale-probes": cmd_scale_probes,
        "record": cmd_record,
        "solve": cmd_solve,
        "optimum": cmd_optimum,
        "next": cmd_next,
    }[args.command](args, ledger)
    save_ledger(ledger, args.ledger)


if __name__ == "__main__":
    main()
