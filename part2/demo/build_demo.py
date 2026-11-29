"""Inline part2/outputs/deck.json into the game template.

Writes two files:
- part2/demo/index.html: the page body for the claude.ai artifact (the artifact host adds <html>/<head>).
- part2/demo/site/index.html: a complete standalone document (GitHub Pages, offline file for the jury),
  with doctype, viewport and link-preview tags. Outside claude.ai the game switches to its fixed-hand challenge.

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
parser.add_argument("--site-url", default="https://adevilleroche.github.io/hickathon-team37/",
                    help="public URL of the standalone site (used in link-preview tags)")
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

site_url = args.site_url.rstrip("/") + "/"
description = ("A card battle across five parliaments and ten topics, built from 1.68 million speeches. "
               "Is it the people or the protocol? Hi!ckathon 2026, team 37.")
head = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="{description}">
<meta name="theme-color" content="#0e1522">
<meta property="og:type" content="website">
<meta property="og:title" content="Chamber Clash">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{site_url}">
<meta property="og:image" content="{site_url}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230e1522'/%3E%3Cpath d='M5 24a11 11 0 0 1 22 0' fill='none' stroke='%23f0bf4c' stroke-width='4'/%3E%3C/svg%3E">
"""
# the template opens with <title>, <meta> and <link>/<style> tags; keep them in <head> and start <body> at the page markup
split = html.index('<div class="wrap">')
site = head + html[:split] + "</head>\n<body>\n" + html[split:] + "\n</body>\n</html>\n"
SITE = HERE / "site"
SITE.mkdir(exist_ok=True)
(SITE / "index.html").write_text(site, encoding="utf-8")
(SITE / ".nojekyll").write_text("", encoding="utf-8")
print(f"wrote {SITE / 'index.html'} (standalone, {len(site.encode()) / 1024:.0f} KB)")
