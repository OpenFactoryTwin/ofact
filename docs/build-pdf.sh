#!/bin/bash
SOURCE_DIR="docs/architecture"
OUTPUT="docs/arc42-documentation.pdf"

pandoc \
  --from markdown \
  --to pdf \
  --output "$OUTPUT" \
  --toc \
  --toc-depth=3 \
  --pdf-engine=xelatex \
  --metadata title="Architecture Documentation" \
  $(ls "$SOURCE_DIR"/[0-9]*.md | sort) \
  && echo "✅ PDF created: $OUTPUT"
