"""Inline part2/outputs/deck.json into the game template -> part2/demo/index.html.

    uv run python part2/demo/build_demo.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import segno

HERE = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument("--join-url", default="https://claude.ai/artifact/8hGrQdRLKzxftmCHqXTALM",
                    help="link the ceremony QR code points to")
args = parser.parse_args()
qr_svg = segno.make(args.join_url, error="m").svg_inline(scale=8, border=2, dark="#0e1522", light="#ffffff")
join = json.dumps({"url": args.join_url, "qr": qr_svg}).replace("<", "\\u003c")
deck = json.loads((HERE.parent / "outputs" / "deck.json").read_text(encoding="utf-8"))
payload = json.dumps(deck, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
template = (HERE / "template.html").read_text(encoding="utf-8")
assert "/*__DECK__*/null" in template and "/*__JOIN__*/null" in template
html = template.replace("/*__DECK__*/null", payload).replace("/*__JOIN__*/null", join)
(HERE / "index.html").write_text(html, encoding="utf-8")
print(f"wrote {HERE / 'index.html'} ({len(payload) / 1024:.0f} KB of deck data)")
