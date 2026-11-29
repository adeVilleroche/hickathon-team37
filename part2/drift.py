"""Protocol drift: is Parliament heating up, or is the transcript?

Reads ``part2/outputs/speeches.pkl`` (speeches of 30+ words, as in
``build_deck.py``) and asks, per chamber, whether the upward yearly arousal
trend survives once length, topic mix and protocol/transcription features
are held fixed.

1. Yearly panel: per chamber-year means (n >= 300) of arousal, valence and
   protocol features, z-scored within chamber.
2. Trend decomposition: speech-level OLS of arousal on year, in three nested
   specs (a) year, (b) + log length + topic fixed effects, (c) + protocol
   features. Slopes are in within-chamber speech SDs per decade, with a block
   bootstrap over years (resample whole years).
3. Regime breaks: adjacent-year jumps in protocol features (|dz| >= 1.5),
   with the arousal jump in the same year.
4. Event windows (2008, 2016, 2020): event year vs the +-2 year baseline.
5. Topic-reweighted yearly arousal: each year's topic mix fixed to the
   chamber's overall mix.

Outputs: part2/outputs/drift.json, part2/outputs/figures/drift_*.pdf|png,
and LaTeX macros in reports/part2/numbers.tex (drift results plus the
headline numbers of ``deck.json``, so the White Book never hand-copies a
number), plus a compact eta-squared figure for the White Book.

    uv run python part2/drift.py            # full analysis
    uv run python part2/drift.py --wb-only  # White Book figures/macros only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_deck import CHAMBER_COLORS, CHAMBERS, MIN_CARD_N, MIN_LOG_WORDS  # noqa: E402

OUT = Path("part2/outputs")
FIG = OUT / "figures"
TEX = Path("reports/part2/numbers.tex")
MIN_YEAR_N = 300
N_BOOT = 1000
EVENTS = (2008, 2016, 2020)
BREAK_DZ = 1.5
PROTOCOL = {
    "exclamation_density": "exclamation marks",
    "question_density": "question marks",
    "native_applause_cue": "applause notes",
    "native_interruption_cue": "interruption notes",
    "en_pronoun_you_density": "'you'",
    "en_polite_address_density": "polite address",
}
RNG = np.random.default_rng(37)


def design(sub: pd.DataFrame, spec: str) -> np.ndarray:
    """Design matrix for one chamber. Year is centred and in decades."""
    cols = [np.ones(len(sub)), (sub["year"].to_numpy(float) - 2010) / 10]
    if spec in ("b", "c"):
        cols.append(sub["log_n_words"].to_numpy(float))
        topics = sub["topic"].fillna("untagged")
        for t in sorted(topics.unique())[1:]:
            cols.append((topics == t).to_numpy(float))
    if spec == "c":
        for f in PROTOCOL:
            x = sub[f].to_numpy(float)
            if np.nanstd(x) > 0:
                cols.append((x - np.nanmean(x)) / np.nanstd(x))
    return np.column_stack(cols)


def trend(sub: pd.DataFrame, spec: str) -> dict:
    """Year slope with a block bootstrap over years via per-year X'X, X'y."""
    y = sub["arousal"].to_numpy(float)
    y = (y - y.mean()) / y.std()  # within-chamber speech SD units
    X = design(sub, spec)
    years = sub["year"].to_numpy()
    uniq = np.unique(years)
    xtx = np.stack([X[years == u].T @ X[years == u] for u in uniq])
    xty = np.stack([X[years == u].T @ y[years == u] for u in uniq])
    point = np.linalg.lstsq(xtx.sum(0), xty.sum(0), rcond=None)[0][1]
    boots = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(uniq), len(uniq))
        if len(np.unique(idx)) < 3:
            continue
        boots.append(np.linalg.lstsq(xtx[idx].sum(0), xty[idx].sum(0), rcond=None)[0][1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": float(point), "lo": float(lo), "hi": float(hi)}


def yearly_panel(sub: pd.DataFrame) -> pd.DataFrame:
    cols = ["arousal", "valence", *PROTOCOL]
    g = sub.groupby("year")
    panel = g[cols].mean()
    panel["n"] = g.size()
    panel = panel[panel["n"] >= MIN_YEAR_N]
    # topic-reweighted arousal: year x topic means, weighted by the chamber's overall topic mix
    topics = sub.assign(topic=sub["topic"].fillna("untagged"))
    mix = topics["topic"].value_counts(normalize=True)
    cell = topics.groupby(["year", "topic"])["arousal"].mean().unstack()
    weights = cell.notna() * mix
    panel["arousal_reweighted"] = (cell.fillna(0) * mix).sum(1) / weights.sum(1)
    return panel


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0


def slope_per_decade(panel: pd.DataFrame, col: str) -> float:
    z = zscore(panel[col])
    return float(np.polyfit(panel.index.to_numpy(float), z.to_numpy(), 1)[0] * 10)


def event_windows(sub: pd.DataFrame) -> dict:
    out = {}
    sd = {c: sub[c].std() for c in ["arousal", *PROTOCOL]}
    for e in EVENTS:
        ev = sub[sub["year"] == e]
        base = sub[sub["year"].isin([e - 2, e - 1, e + 1, e + 2])]
        if len(ev) < MIN_YEAR_N or base["year"].nunique() < 3:
            continue
        row = {}
        for c in ["arousal", *PROTOCOL]:
            if sd[c] == 0:
                continue
            diff = (ev[c].mean() - base[c].mean()) / sd[c]
            se = np.sqrt(ev[c].var() / len(ev) + base[c].var() / len(base)) / sd[c]
            row[c] = {"d": round(float(diff), 3), "se": round(float(se), 3)}
        out[str(e)] = row
    return out


def regime_breaks(panel: pd.DataFrame) -> list[dict]:
    z = panel[["arousal", *PROTOCOL]].apply(zscore)
    years = z.index.to_numpy()
    breaks = []
    for i in range(1, len(years)):
        if years[i] - years[i - 1] != 1:
            continue
        dz = z.iloc[i] - z.iloc[i - 1]
        for f in PROTOCOL:
            if abs(dz[f]) >= BREAK_DZ:
                breaks.append(
                    {
                        "year": int(years[i]),
                        "feature": f,
                        "dz": round(float(dz[f]), 2),
                        "arousal_dz": round(float(dz["arousal"]), 2),
                    }
                )
    return breaks


def decomposition_figure(result: dict, figsize: tuple[float, float], stem: str, png: bool = False) -> None:
    """Trend decomposition: slope a/b/c per chamber with bootstrap CI."""
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    order = list(CHAMBERS)
    fig, ax = plt.subplots(figsize=figsize)
    specs = [("a", "raw trend", "#9dc8f7"), ("b", "+ length & topic", "#4a90e2"), ("c", "+ protocol", "#1b3f7a")]
    x = np.arange(len(order))
    for k, (spec, label, color) in enumerate(specs):
        vals = [result["chambers"][s]["trend"][spec] for s in order]
        mid = [v["slope"] for v in vals]
        err = [[v["slope"] - v["lo"] for v in vals], [v["hi"] - v["slope"] for v in vals]]
        ax.bar(x + (k - 1) * 0.27, mid, 0.25, color=color, label=label, yerr=err, error_kw={"lw": 0.7, "capsize": 1.5})
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(x, [CHAMBERS[s]["short"] for s in order])
    ax.set_ylabel("arousal change\n(speech SD / decade)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, handlelength=1, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / f"{stem}.pdf")
    if png:
        fig.savefig(FIG / f"{stem}.png", dpi=200)
    plt.close(fig)


def figures(result: dict, panels: dict[str, pd.DataFrame]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    order = list(CHAMBERS)

    decomposition_figure(result, (3.4, 2.1), "drift_decomposition", png=True)

    # Small multiples: arousal vs protocol features, z within chamber
    fig, axes = plt.subplots(1, len(order), figsize=(7.0, 1.6), sharey=True)
    for ax, s in zip(axes, order):
        p = panels[s]
        for f, color in (("exclamation_density", "#ec4647"), ("en_pronoun_you_density", "#f2a600"), ("native_applause_cue", "#999999")):
            if p[f].std() > 0:
                ax.plot(p.index, zscore(p[f]), color=color, lw=0.9, alpha=0.9)
        ax.plot(p.index, zscore(p["arousal"]), color="#1b3f7a", lw=1.8)
        ax.set_title(CHAMBERS[s]["short"], fontsize=8)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("z within chamber")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], color="#1b3f7a", lw=1.8, label="arousal"),
            Line2D([], [], color="#ec4647", lw=0.9, label="'!'"),
            Line2D([], [], color="#f2a600", lw=0.9, label="'you'"),
            Line2D([], [], color="#999999", lw=0.9, label="applause notes"),
        ],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.tight_layout(pad=0.3, rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "drift_panel.pdf")
    fig.savefig(FIG / "drift_panel.png", dpi=200)
    plt.close(fig)


def deck_numbers() -> list[str]:
    """Headline numbers of the Chamber Clash analysis, read from deck.json."""
    deck = json.loads((OUT / "deck.json").read_text(encoding="utf-8"))
    eta = {r["feature"]: r for r in deck["analysis"]}
    macro = {
        "etaPolite": f"{100 * eta['en_polite_address_density']['eta2']:.0f}",
        "etaQuestion": f"{100 * eta['question_density']['eta2']:.0f}",
        "etaYou": f"{100 * eta['en_pronoun_you_density']['eta2']:.0f}",
        "etaExcl": f"{100 * eta['exclamation_density']['eta2']:.0f}",
        "etaArousal": f"{100 * eta['arousal']['eta2']:.1f}",
        "etaValence": f"{100 * eta['valence']['eta2']:.1f}",
        "etaConfront": f"{100 * eta['en_confrontation_density']['eta2']:.2f}",
        "ratioExcl": f"{eta['exclamation_density']['max_min_ratio']:.0f}",
        "ratioYou": f"{eta['en_pronoun_you_density']['max_min_ratio']:.0f}",
        "arousalSpreadPct": f"{100 * (eta['arousal']['max_min_ratio'] - 1):.1f}",
        "nSpeeches": f"{deck['corpus']['speeches'] / 1e6:.2f}",
        "nSpeechesLong": f"{deck['corpus']['speeches_30w']:,}".replace(",", "{,}"),
        "nCards": str(len(deck["cards"])),
        "nTagged": f"{deck['corpus']['tagged']:,}".replace(",", "{,}"),
        "minCardN": str(MIN_CARD_N),
    }
    # the Senat trap: coolest heat and loudest shouting, counted per topic
    cards = pd.DataFrame([{"chamber": c["chamber"], "topic": c["topic"], **c["stats"]} for c in deck["cards"]])
    coolest = cards.loc[cards.groupby("topic")["heat"].idxmin(), "chamber"]
    loudest = cards.loc[cards.groupby("topic")["shouting"].idxmax(), "chamber"]
    combative = cards.loc[cards.groupby("topic")["fight"].idxmax(), "chamber"]
    hedger = cards.loc[cards.groupby("topic")["hedging"].idxmax(), "chamber"]
    fightest_topic = cards.loc[cards.groupby("chamber")["fight"].idxmax(), "topic"]
    gloomiest = cards.loc[cards.groupby("chamber")["sunshine"].idxmin(), "topic"]
    macro.update(
        {
            "nTopics": str(cards["topic"].nunique()),
            "senatCoolest": str(int((coolest == "senat").sum())),
            "senatLoudest": str(int((loudest == "senat").sum())),
            "usFight": str(int((combative == "us_congress").sum())),
            "hocHedge": str(int((hedger == "uk_commons").sum())),
            "defenceFight": str(int((fightest_topic == "Defence & world").sum())),
            "immigrationGloomiest": str(int((gloomiest == "Immigration").sum())),
        }
    )
    order = lambda d: " > ".join(CHAMBERS[k]["short"] for k, _ in sorted(d.items(), key=lambda kv: -kv[1]))  # noqa: E731
    macro["rankRaw"] = order(deck["raw_vs_matched"]["arousal"]["raw"])
    macro["rankMatched"] = order(deck["raw_vs_matched"]["arousal"]["matched"])
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macro.items()]


def eta_figure() -> None:
    """Compact protocol-vs-mood bar chart for the one-page White Book."""
    deck = json.loads((OUT / "deck.json").read_text(encoding="utf-8"))
    frame = pd.DataFrame(deck["analysis"]).sort_values("eta2")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    colors = ["#ec4647" if k == "protocol" else "#257de0" for k in frame["kind"]]
    ax.barh(frame["label"], frame["eta2"] * 100, color=colors, height=0.65)
    ax.set_xlabel("% of variance explained by the chamber ($\\eta^2$)")
    ax.tick_params(axis="y", labelsize=5.5, length=1.5, pad=1)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.xaxis.label.set_size(7)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color="#ec4647", label="protocol / transcription"), Patch(color="#257de0", label="emotion")],
        loc="lower right", frameon=False, fontsize=6.5,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "wb_protocol_vs_mood.pdf")
    plt.close(fig)


TOPIC_SHORT = {
    "Climate & energy": "Climate", "Defence & world": "Defence", "Democracy": "Democracy",
    "Digital & AI": "Digital", "Economy & jobs": "Economy", "Europe": "Europe", "Health": "Health",
    "Immigration": "Immigr.", "Pensions & welfare": "Pensions", "Public finances": "Finances",
}


def wb_heatmaps() -> None:
    """Fight and hedging percentiles per chamber x topic, best cell outlined.

    Fight: the top topic of each chamber (row max). Hedging: the top chamber
    of each topic (column max). Matches the two claims of White Book 1.3.
    """
    from matplotlib.patches import Rectangle

    deck = json.loads((OUT / "deck.json").read_text(encoding="utf-8"))
    cards = pd.DataFrame([{"chamber": c["chamber"], "topic": c["topic"], **c["stats"]} for c in deck["cards"]])
    rows, cols = list(CHAMBERS), deck["topics"]
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.4), sharey=True)
    for ax, (stat, title, axis) in zip(axes, [("fight", "Fight: most combative topic of each chamber", 1),
                                              ("hedging", "Hedging: most hedging chamber on each topic", 0)]):
        grid = cards.pivot(index="chamber", columns="topic", values=stat).reindex(index=rows, columns=cols).to_numpy()
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=130, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if grid[i, j] > 75 else "#191919")
        best = grid.argmax(axis=axis)
        cells = [(i, best[i]) for i in range(len(rows))] if axis == 1 else [(best[j], j) for j in range(len(cols))]
        for i, j in cells:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#ec4647", lw=1.3))
        ax.set_xticks(range(len(cols)), [TOPIC_SHORT.get(t, t) for t in cols], rotation=35, ha="right", fontsize=6)
        ax.set_yticks(range(len(rows)), [CHAMBERS[s]["short"] for s in rows])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, fontsize=7, loc="left")
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(FIG / "wb_heatmaps.pdf")
    plt.close(fig)


def write_tex(result: dict) -> None:
    letters = {"assemblee": "AN", "senat": "SEN", "uk_commons": "HoC", "us_congress": "USC", "it_camera": "CdD"}
    lines = ["% generated by part2/drift.py, do not edit"]
    for s, c in result["chambers"].items():
        tag = letters[s]
        for spec in "abc":
            lines.append(f"\\newcommand{{\\drift{tag}{spec.upper()}}}{{{c['trend'][spec]['slope']:+.2f}}}")
        lines.append(f"\\newcommand{{\\drift{tag}Kept}}{{{c['kept_pct']:.0f}}}")
        lines.append(f"\\newcommand{{\\drift{tag}Reweighted}}{{{c['yearly_slope']['arousal_reweighted']:+.2f}}}")
    s = result["summary"]
    lines.append(f"\\newcommand{{\\driftMedianKept}}{{{s['median_kept_pct']:.0f}}}")
    lines.append(f"\\newcommand{{\\driftNBreaks}}{{{s['n_breaks']}}}")
    lines.append(f"\\newcommand{{\\driftNPositiveC}}{{{s['n_positive_c']}}}")
    lines.append(f"\\newcommand{{\\driftMedianSlope}}{{{s['median_slope_c']:.2f}}}")
    lines.append(f"\\newcommand{{\\driftMaxEvent}}{{{s['max_event_abs']:.2f}}}")
    lines.append(f"\\newcommand{{\\chamberSpreadSD}}{{{s['chamber_spread_sd']:.2f}}}")
    lines.append(f"\\newcommand{{\\driftDecadeShare}}{{{s['decade_share_of_spread']:.0f}}}")
    lines += deck_numbers()
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if "--wb-only" in sys.argv:  # White Book figures + macros from saved drift.json
        result = json.loads((OUT / "drift.json").read_text(encoding="utf-8"))
        eta_figure()
        wb_heatmaps()
        decomposition_figure(result, (3.4, 1.4), "wb_drift")
        write_tex(result)
        return
    data = pd.read_pickle(OUT / "speeches.pkl")
    data = data.dropna(subset=["arousal", "valence", "year"])
    data = data[data["log_n_words"] >= MIN_LOG_WORDS]
    result: dict = {"chambers": {}}
    panels = {}
    for s in CHAMBERS:
        sub = data[data["source"] == s].copy()
        counts = sub["year"].value_counts()
        sub = sub[sub["year"].isin(counts[counts >= MIN_YEAR_N].index)]
        sub[list(PROTOCOL)] = sub[list(PROTOCOL)].fillna(0)
        panel = yearly_panel(sub)
        panels[s] = panel
        tr = {spec: trend(sub, spec) for spec in "abc"}
        kept = 100 * tr["c"]["slope"] / tr["a"]["slope"] if tr["a"]["slope"] != 0 else float("nan")
        result["chambers"][s] = {
            "years": [int(panel.index.min()), int(panel.index.max())],
            "n": int(len(sub)),
            "trend": tr,
            "kept_pct": float(kept),
            "yearly_slope": {c: slope_per_decade(panel, c) for c in ["arousal", "arousal_reweighted", "valence", *PROTOCOL] if panel[c].std() > 0},
            "corr_with_arousal": {f: float(zscore(panel[f]).corr(zscore(panel["arousal"]))) for f in PROTOCOL if panel[f].std() > 0},
            "breaks": regime_breaks(panel),
            "events": event_windows(sub),
            "panel": {int(y): {k: round(float(v), 5) for k, v in r.items()} for y, r in panel.iterrows()},
        }
        print(f"{s}: a={tr['a']['slope']:+.3f} [{tr['a']['lo']:+.3f},{tr['a']['hi']:+.3f}]  "
              f"b={tr['b']['slope']:+.3f}  c={tr['c']['slope']:+.3f} [{tr['c']['lo']:+.3f},{tr['c']['hi']:+.3f}]  kept={kept:.0f}%")
    ch = result["chambers"].values()
    result["summary"] = {
        "median_kept_pct": float(np.median([c["kept_pct"] for c in ch])),
        "n_breaks": int(sum(len(c["breaks"]) for c in ch)),
        "n_positive_c": int(sum(c["trend"]["c"]["lo"] > 0 for c in ch)),
        "median_slope_c": float(np.median([c["trend"]["c"]["slope"] for c in ch])),
        "max_event_abs": float(max(abs(r["arousal"]["d"]) for c in ch for r in c["events"].values())),
    }
    means = data.groupby("source")["arousal"].mean()
    sds = data.groupby("source")["arousal"].std()
    spread = float((means.max() - means.min()) / sds.mean())
    result["summary"]["chamber_spread_sd"] = spread
    result["summary"]["decade_share_of_spread"] = 100 * result["summary"]["median_slope_c"] / spread
    (OUT / "drift.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    figures(result, panels)
    eta_figure()
    wb_heatmaps()
    decomposition_figure(result, (3.4, 1.4), "wb_drift")
    write_tex(result)
    for s, c in result["chambers"].items():
        print(s, "yearly slopes:", {k: round(v, 2) for k, v in c["yearly_slope"].items()})
        print("   corr with arousal:", {k: round(v, 2) for k, v in c["corr_with_arousal"].items()})
        print("   breaks:", c["breaks"])
        print("   events:", {e: {k: v["d"] for k, v in r.items()} for e, r in c["events"].items()})
    print(result["summary"])


if __name__ == "__main__":
    main()
