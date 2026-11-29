#!/bin/sh
# usage: check_pages.sh file.pdf max_pages
pages=$(pdfinfo "$1" | awk '/^Pages:/ {print $2}')
if [ "$pages" -gt "$2" ]; then echo "FAIL: $1 has $pages pages (limit $2)"; exit 1; fi
grep -q "undefined" "${1%.pdf}.log" && { echo "FAIL: undefined references in ${1%.pdf}.log"; exit 1; }
echo "OK: $1 has $pages page(s) (limit $2)"
