#!/usr/bin/env bash
# Convert chapter .md (MyST) files to .ipynb so Colab badges work.
# Run after editing chapters, then commit the notebooks/ folder.
set -e
for f in book/ch*.md; do
  jupytext --to ipynb "$f" -o "notebooks/$(basename "${f%.md}").ipynb"
done
