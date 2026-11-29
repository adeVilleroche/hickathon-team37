# Build the Part 1 paper (max 2 pages) and the Part 2 White Book (max 1 page).
# Exceeding a page limit disqualifies the team, so the build fails if it happens.
#   make -C reports          # PDFs from the current numbers/figures
#   make -C reports assets   # regenerate numbers + figures first (needs pipeline outputs)

LATEX = pdflatex -interaction=nonstopmode -halt-on-error

all: part1 part2

assets:
	cd .. && uv run python reports/part1/make_assets.py && uv run python part2/drift.py

part1:
	cd part1 && $(LATEX) report_part1.tex >/dev/null && bibtex -terse report_part1 && $(LATEX) report_part1.tex >/dev/null && $(LATEX) report_part1.tex >/dev/null
	@./check_pages.sh part1/report_part1.pdf 2

part2:
	cd part2 && $(LATEX) whitebook.tex >/dev/null && $(LATEX) whitebook.tex >/dev/null
	@./check_pages.sh part2/whitebook.pdf 1

clean:
	rm -f */*.aux */*.log */*.out */*.bbl */*.blg

.PHONY: all assets part1 part2 clean
