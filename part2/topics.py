"""Topic tagging with the organizers' trilingual theme dictionary.

Each speech is matched against the dictionary terms of its own language
(French for assemblee/senat, English for uk_commons/us_congress, Italian for
it_camera). A term flagged "Polysémique" counts half. A speech gets the topic
with the highest score if that score reaches ``MIN_SCORE``; otherwise it is
left untagged.

    uv run python part2/topics.py --sample   # print tagged excerpts to eyeball precision
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

DICTIONARY = Path("data/dictionnaire_thematiques_parlement.xlsx")
LANG_COLUMN = {"fr": "Terme (FR)", "en": "English", "it": "Italiano"}
SOURCE_LANG = {
    "assemblee": "fr",
    "senat": "fr",
    "uk_commons": "en",
    "us_congress": "en",
    "it_camera": "it",
}
MIN_SCORE = 2.0

# Chamber-procedure words ("majority", "order of the day", "amendments") fire in a
# large share of all speeches regardless of subject, and a few terms are false
# friends ("visto" = "seen", "euro" = the currency). They are ignored.
STOP_TERMS = {
    "fr": {"majorité", "opposition", "parlement", "sénat", "assemblée nationale", "ordre du jour", "euro"},
    "en": {"opposition", "parliament", "majority", "senate", "house of commons", "euro"},
    "it": {"maggioranza", "ordine del giorno", "parlamento", "emendamenti", "opposizione", "senato",
           "camera dei deputati", "visto", "euro", "media", "gruppo parlamentare"},
}

TOPIC_SHORT = {
    "Économie & emploi": "Economy & jobs",
    "Finances publiques": "Public finances",
    "Retraites & social": "Pensions & welfare",
    "Immigration & asile": "Immigration",
    "Europe & souveraineté": "Europe",
    "Climat & énergie": "Climate & energy",
    "Santé & crise sanitaire": "Health",
    "Institutions & démocratie": "Democracy",
    "International & défense": "Defence & world",
    "Numérique, IA & info": "Digital & AI",
}


def _normalise(text: str) -> str:
    return text.lower().replace("’", "'").replace("`", "'")


def fold_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def prepare(text: str, lang: str) -> str:
    # the Italian transcripts are stored without accents ("piu", "cosi"), so fold both sides
    text = _normalise(text)
    return fold_accents(text) if lang == "it" else text


@lru_cache(maxsize=1)
def load_terms() -> pd.DataFrame:
    """One row per (topic, language, term, weight)."""
    sheets = pd.read_excel(DICTIONARY, sheet_name=None, header=None)
    rows = []
    for name, frame in sheets.items():
        topic_fr = str(frame.iloc[0, 0]).strip()
        body = frame.iloc[3:].copy()
        body.columns = [str(c) for c in frame.iloc[2]]
        for _, row in body.iterrows():
            weight = 0.5 if str(row.get("Polysémique", "")).strip().lower() == "oui" else 1.0
            for lang, column in LANG_COLUMN.items():
                term = row.get(column)
                if isinstance(term, str) and term.strip():
                    term = _normalise(term.strip())
                    if term in STOP_TERMS[lang]:
                        continue
                    rows.append(
                        {
                            "topic": TOPIC_SHORT.get(topic_fr, topic_fr),
                            "sheet": name,
                            "lang": lang,
                            "term": fold_accents(term) if lang == "it" else term,
                            "weight": weight,
                        }
                    )
    terms = pd.DataFrame(rows)
    # a term appearing under several topics in one language is ambiguous: keep its first topic only
    return terms.drop_duplicates(["lang", "term"]).reset_index(drop=True)


@lru_cache(maxsize=3)
def compiled(lang: str) -> tuple[re.Pattern[str], dict[str, tuple[str, float]]]:
    terms = load_terms()
    terms = terms[terms["lang"] == lang]
    lookup = {t: (topic, w) for t, topic, w in zip(terms["term"], terms["topic"], terms["weight"])}
    plural = "(?:s|x)?" if lang == "fr" else "(?:s|es)?" if lang == "en" else ""
    # longest first so multi-word expressions win over their sub-words
    alternation = "|".join(re.escape(t) for t in sorted(lookup, key=len, reverse=True))
    pattern = re.compile(rf"(?<![\w])({alternation}){plural}(?![\w])")
    return pattern, lookup


def score_text(text: str, lang: str) -> dict[str, float]:
    pattern, lookup = compiled(lang)
    scores: dict[str, float] = {}
    for match in pattern.finditer(prepare(text, lang)):
        topic, weight = lookup[match.group(1)]
        scores[topic] = scores.get(topic, 0.0) + weight
    return scores


def tag(text: str, lang: str) -> tuple[str | None, float]:
    if not isinstance(text, str) or not text:
        return None, 0.0
    scores = score_text(text, lang)
    if not scores:
        return None, 0.0
    topic, best = max(scores.items(), key=lambda kv: kv[1])
    return (topic, best) if best >= MIN_SCORE else (None, best)


def _sample(per_cell: int, seed: int) -> None:
    files = [
        ("data/x_train_final.csv", {}),
        ("data/x_Italia.csv", {"source": "it_camera"}),
    ]
    for path, fill in files:
        frame = pd.read_csv(path, usecols=["clean_text"] + ([] if fill else ["source"]), nrows=60000)
        for key, value in fill.items():
            frame[key] = value
        for source, group in frame.groupby("source"):
            lang = SOURCE_LANG[source]
            tagged = group["clean_text"].map(lambda t: tag(t, lang))
            group = group.assign(topic=[t for t, _ in tagged], score=[s for _, s in tagged])
            print(f"\n######## {source}: tagged {group['topic'].notna().mean():.1%}")
            print(group["topic"].value_counts().to_string())
            for topic, cell in group.dropna(subset=["topic"]).groupby("topic"):
                print(f"\n--- {source} / {topic}")
                for _, row in cell.sample(min(per_cell, len(cell)), random_state=seed).iterrows():
                    hits = score_text(row["clean_text"], lang)
                    print(f"  [{row['score']:.1f}] {hits} :: {row['clean_text'][:160]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--per-cell", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    terms = load_terms()
    print(terms.groupby(["topic", "lang"]).size().unstack().to_string())
    if args.sample:
        _sample(args.per_cell, args.seed)
