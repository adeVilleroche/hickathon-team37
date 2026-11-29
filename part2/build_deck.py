"""Turn the speech table into the Chamber Clash deck + the report's analysis.

Inputs: ``part2/outputs/speeches.pkl`` (``build_dataset.py``).
Outputs:
- ``part2/outputs/deck.json``: cards (chamber x topic), stat metadata,
  "protocol vs mood" analysis and yearly heat series. Aggregates only.
- ``part2/outputs/figures/*.png``: report figures.

    uv run python part2/build_deck.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("part2/outputs")
FIG = OUT / "figures"
MIN_LOG_WORDS = np.log(30)  # drop procedural one-liners
MIN_CARD_N = 150

CHAMBERS = {
    "assemblee": {"name": "Assemblée nationale", "short": "AN", "country": "France", "lang": "French"},
    "senat": {"name": "Sénat", "short": "SEN", "country": "France", "lang": "French"},
    "uk_commons": {"name": "House of Commons", "short": "HoC", "country": "United Kingdom", "lang": "English"},
    "us_congress": {"name": "US Congress", "short": "USC", "country": "United States", "lang": "English"},
    "it_camera": {"name": "Camera dei Deputati", "short": "CdD", "country": "Italy", "lang": "Italian"},
}
CHAMBER_COLORS = {  # dataviz reference palette, slots 1-5 in fixed order
    "assemblee": "#257de0",
    "senat": "#f47230",
    "uk_commons": "#00b894",
    "us_congress": "#f2a600",
    "it_camera": "#ee7fac",
}

# Card stats. Composite stats average the card-level percentile ranks of their parts.
STATS = [
    {
        "key": "heat",
        "label": "Heat",
        "parts": ["arousal"],
        "blurb": "How aroused the language is: urgency, alarm, excitement (EmoBank-trained arousal).",
        "kind": "emotion",
    },
    {
        "key": "sunshine",
        "label": "Sunshine",
        "parts": ["valence"],
        "blurb": "How positive the language is (EmoBank-trained valence).",
        "kind": "emotion",
    },
    {
        "key": "swings",
        "label": "Mood swings",
        "parts": ["ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change"],
        "blurb": "How sharply emotion jumps from one word to the next.",
        "kind": "emotion",
    },
    {
        "key": "fight",
        "label": "Fight",
        "parts": ["en_confrontation_density", "ctx_negative_high_arousal_fraction"],
        "blurb": "Confrontational words and angry, high-arousal negativity.",
        "kind": "emotion",
    },
    {
        "key": "teamwork",
        "label": "Teamwork",
        "parts": ["en_cooperation_density", "en_pronoun_we_density"],
        "blurb": "Cooperation vocabulary and the collective 'we'.",
        "kind": "emotion",
    },
    {
        "key": "hedging",
        "label": "Hedging",
        "parts": ["en_hedging_density"],
        "blurb": "Caution words: perhaps, might, it seems.",
        "kind": "emotion",
    },
    {
        "key": "shouting",
        "label": "Shouting",
        "parts": ["exclamation_density"],
        "blurb": "Exclamation marks. A trap: French transcribers write '!' by convention, so this measures protocol, not passion.",
        "kind": "trap",
    },
]

SUPERLATIVES = {
    "heat": ("Hottest", "Coolest"),
    "sunshine": ("Sunniest", "Gloomiest"),
    "swings": ("Most volatile", "Steadiest"),
    "fight": ("Most combative", "Most peaceful"),
    "teamwork": ("Most collective", "Least collective"),
    "hedging": ("Most cautious", "Most assertive"),
}

# Features compared in the "protocol vs mood" analysis.
ANALYSIS_FEATURES = {
    "exclamation_density": ("Exclamation marks", "protocol"),
    "native_applause_cue": ("Applause notes", "protocol"),
    "en_pronoun_you_density": ("'you' address", "protocol"),
    "en_polite_address_density": ("Polite address", "protocol"),
    "question_density": ("Question marks", "protocol"),
    "en_thanks_density": ("Thanks", "protocol"),
    "arousal": ("Arousal (model)", "emotion"),
    "valence": ("Valence (model)", "emotion"),
    "nrc_A_mean": ("Arousal (lexicon)", "emotion"),
    "nrc_V_mean": ("Valence (lexicon)", "emotion"),
    "ctx_negative_high_arousal_fraction": ("Angry negativity", "emotion"),
    "en_confrontation_density": ("Confrontation", "emotion"),
    "en_hedging_density": ("Hedging", "emotion"),
    "en_cooperation_density": ("Cooperation", "emotion"),
    "ctx_arousal_abs_adjacent_change": ("Arousal swings", "emotion"),
}


def eta_squared(values: pd.Series, groups: pd.Series) -> float:
    """Share of a feature's variance explained by the chamber (one-way ANOVA)."""
    values = values.astype(float)
    grand = values.mean()
    total = ((values - grand) ** 2).sum()
    between = values.groupby(groups).agg(["mean", "size"])
    between = (between["size"] * (between["mean"] - grand) ** 2).sum()
    return float(between / total) if total > 0 else 0.0


def pct_rank(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, method="average") * 100


def build_cards(tagged: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    raw_cols = sorted({p for s in STATS for p in s["parts"]})
    grouped = tagged.groupby(["source", "topic"])
    cards = grouped[raw_cols].mean()
    cards["n"] = grouped.size()
    cards["year_min"] = grouped["year"].min().astype(int)
    cards["year_max"] = grouped["year"].max().astype(int)
    cards = cards[cards["n"] >= MIN_CARD_N].copy()
    for stat in STATS:
        ranks = pd.concat([pct_rank(cards[p]) for p in stat["parts"]], axis=1).mean(axis=1)
        # re-rank the composite so every stat spreads 1..100 across the deck
        cards[stat["key"]] = np.round(pct_rank(ranks)).astype(int)
    cards = cards.reset_index()

    records = []
    for _, row in cards.iterrows():
        same_topic = cards[cards["topic"] == row["topic"]]
        candidates = []  # (gap to the runner-up, phrase) for stats where this card is first or last
        for stat in STATS:
            if stat["kind"] == "trap":
                continue
            values = same_topic.set_index("source")[stat["key"]].sort_values(ascending=False)
            others = values.drop(row["source"])
            if values.index[0] == row["source"]:
                candidates.append((row[stat["key"]] - others.max(), SUPERLATIVES[stat["key"]][0]))
            elif values.index[-1] == row["source"]:
                candidates.append((others.min() - row[stat["key"]], SUPERLATIVES[stat["key"]][1]))
        if candidates:
            _, word = max(candidates)
            tell = f"{word} {row['topic']} debate of all {len(same_topic)} chambers."
        else:
            best = max((s for s in STATS if s["kind"] != "trap"), key=lambda s: row[s["key"]])
            tell = f"Strongest suit: {best['label']} ({row[best['key']]}/100)."
        own = cards[cards["source"] == row["source"]]
        inside = []
        for stat in STATS:
            if stat["kind"] == "trap":
                continue
            values = own.set_index("topic")[stat["key"]]
            others = values.drop(row["topic"])
            if row[stat["key"]] > others.max():
                inside.append((row[stat["key"]] - others.max(), SUPERLATIVES[stat["key"]][0]))
            elif row[stat["key"]] < others.min():
                inside.append((others.min() - row[stat["key"]], SUPERLATIVES[stat["key"]][1]))
        name = CHAMBERS[row["source"]]["name"]
        topic_fact = f"{max(inside)[1]} topic in the {name}." if inside else ""
        records.append(
            {
                "id": f"{row['source']}|{row['topic']}",
                "chamber": row["source"],
                "topic": row["topic"],
                "n": int(row["n"]),
                "years": [int(row["year_min"]), int(row["year_max"])],
                "stats": {s["key"]: int(row[s["key"]]) for s in STATS},
                "raw": {c: round(float(row[c]), 5) for c in raw_cols},
                "tell": tell,
                "topic_fact": topic_fact,
            }
        )
    return cards, records


def protocol_vs_mood(long: pd.DataFrame) -> list[dict]:
    rows = []
    for column, (label, kind) in ANALYSIS_FEATURES.items():
        sub = long[[column, "source"]].dropna()
        means = sub.groupby("source")[column].mean()
        rows.append(
            {
                "feature": column,
                "label": label,
                "kind": kind,
                "eta2": round(eta_squared(sub[column], sub["source"]), 4),
                "max_min_ratio": round(float(means.max() / means.min()), 2) if means.min() > 0 else None,
                "means": {k: round(float(v), 5) for k, v in means.items()},
            }
        )
    return sorted(rows, key=lambda r: -r["eta2"])


def raw_vs_matched(long: pd.DataFrame, tagged: pd.DataFrame) -> dict:
    """Chamber heat/sunshine: all speeches vs the same topic basket (equal weight per topic)."""
    out = {}
    for axis in ("arousal", "valence"):
        raw = long.groupby("source")[axis].mean()
        per_topic = tagged.groupby(["source", "topic"])[axis].mean().unstack()
        common = per_topic.dropna(axis=1)  # topics every chamber has
        matched = common.mean(axis=1)
        out[axis] = {
            "raw": {k: round(float(v), 4) for k, v in raw.items()},
            "matched": {k: round(float(v), 4) for k, v in matched.items()},
            "topics_used": list(common.columns),
        }
    return out


def yearly_heat(long: pd.DataFrame) -> dict:
    yearly = long.dropna(subset=["year"]).groupby(["source", "year"]).agg(
        arousal=("arousal", "mean"), n=("arousal", "size")
    )
    yearly = yearly[yearly["n"] >= 300].reset_index()
    out = {}
    for source, group in yearly.groupby("source"):
        z = (group["arousal"] - group["arousal"].mean()) / group["arousal"].std()
        out[source] = [[int(y), round(float(v), 3)] for y, v in zip(group["year"], z)]
    return out


def figures(analysis: list[dict], cards: pd.DataFrame, matched: dict, yearly: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. How much the chamber explains each feature
    frame = pd.DataFrame(analysis).sort_values("eta2")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#ec4647" if k == "protocol" else "#257de0" for k in frame["kind"]]
    ax.barh(frame["label"], frame["eta2"] * 100, color=colors, height=0.6)
    ax.set_xlabel("% of variance explained by the chamber (eta²)")
    ax.set_title("Chambers differ most on protocol, not mood")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color="#ec4647", label="protocol / transcription"), Patch(color="#257de0", label="emotion")],
        loc="lower right",
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(FIG / "protocol_vs_mood.png", dpi=180)
    plt.close(fig)

    # 2. Heatmap chamber x topic for Heat
    pivot = cards.pivot(index="source", columns="topic", values="heat").reindex(list(CHAMBERS))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(pivot.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), [CHAMBERS[s]["name"] for s in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, int(v), ha="center", va="center", fontsize=8, color="white" if v > 60 else "#191919")
    ax.set_title("Heat (arousal percentile across all cards), by chamber and topic")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(FIG / "heat_heatmap.png", dpi=180)
    plt.close(fig)

    # 3. Raw vs topic-matched arousal
    fig, ax = plt.subplots(figsize=(6, 3.4))
    order = list(CHAMBERS)
    x = np.arange(len(order))
    raw = [matched["arousal"]["raw"][s] for s in order]
    mat = [matched["arousal"]["matched"][s] for s in order]
    ax.bar(x - 0.18, raw, 0.34, label="all speeches", color="#9dc8f7")
    ax.bar(x + 0.18, mat, 0.34, label="same topic basket", color="#1b64be")
    ax.set_xticks(x, [CHAMBERS[s]["short"] for s in order])
    lo = min(raw + mat)
    hi = max(raw + mat)
    ax.set_ylim(lo - (hi - lo) * 0.6, hi + (hi - lo) * 0.3)
    ax.set_ylabel("mean arousal")
    ax.set_title("Arousal by chamber: raw vs topic-matched")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "raw_vs_matched.png", dpi=180)
    plt.close(fig)

    # 4. Yearly heat
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for source, series in yearly.items():
        ys, vs = zip(*series)
        ax.plot(ys, vs, lw=2, color=CHAMBER_COLORS[source], label=CHAMBERS[source]["short"])
    for year, label in ((2008, "financial crisis"), (2016, "Brexit vote"), (2020, "COVID-19")):
        ax.axvline(year, color="#999999", lw=1, ls=":")
        ax.text(year + 0.2, ax.get_ylim()[1] * 0.9, label, fontsize=8, color="#666666")
    ax.set_ylabel("arousal (z within chamber)")
    ax.set_title("Yearly heat per chamber")
    ax.legend(frameon=False, ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "yearly_heat.png", dpi=180)
    plt.close(fig)


def main() -> None:
    data = pd.read_pickle(OUT / "speeches.pkl")
    data = data.dropna(subset=["arousal", "valence"])
    long = data[data["log_n_words"] >= MIN_LOG_WORDS]
    tagged = long.dropna(subset=["topic"])
    print(long.groupby("source").size().rename("speeches>=30w").to_frame().join(
        tagged.groupby("source").size().rename("tagged")
    ))

    cards, records = build_cards(tagged)
    analysis = protocol_vs_mood(long)
    matched = raw_vs_matched(long, tagged)
    yearly = yearly_heat(long)
    figures(analysis, cards, matched, yearly)

    deck = {
        "chambers": {k: {**v, "color": CHAMBER_COLORS[k]} for k, v in CHAMBERS.items()},
        "topics": sorted(cards["topic"].unique().tolist()),
        "stats": [{k: s[k] for k in ("key", "label", "blurb", "kind")} for s in STATS],
        "cards": records,
        "analysis": analysis,
        "raw_vs_matched": matched,
        "yearly_heat": yearly,
        "corpus": {
            "speeches": int(len(data)),
            "speeches_30w": int(len(long)),
            "tagged": int(len(tagged)),
            "by_chamber": {k: int(v) for k, v in long.groupby("source").size().items()},
            "years": {k: [int(a), int(b)] for k, (a, b) in long.groupby("source")["year"].agg(["min", "max"]).iterrows()},
        },
    }
    (OUT / "deck.json").write_text(json.dumps(deck, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"cards={len(records)}")
    print(cards.groupby("source").size().rename("cards"))
    print(pd.DataFrame(analysis)[["label", "kind", "eta2", "max_min_ratio"]].to_string(index=False))
    print(json.dumps(matched, indent=1)[:1500])


if __name__ == "__main__":
    main()
