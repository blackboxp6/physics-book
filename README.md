# General Physics from First Principles

Lecture notes site (Jupyter Book → GitHub Pages).

## One-time setup
1. Create a GitHub repo and push this folder to branch `main`.
2. Replace `YOUR-USER/YOUR-REPO` (search the whole project) and `YOUR NAME` in `book/_config.yml`.
3. GitHub → **Settings → Pages → Source: GitHub Actions**.
4. Push. The site appears at `https://YOUR-USER.github.io/YOUR-REPO/`.

## Preview locally
    pip install -r requirements.txt
    jupyter-book build book          # open book/_build/html/index.html

## Colab badges
    ./tools/make_notebooks.sh        # writes notebooks/*.ipynb; commit them

## Adding a chapter
1. Copy `book/ch02_kinematics.md` to `book/chNN_topic.md`, keep the 8-part structure.
2. Add `- file: chNN_topic` to `book/_toc.yml`.
3. Put datasets in `book/data/` (see `tools/make_data.py`) and test: all code cells run top to bottom.

Sample datasets are *simulated*. Replace them with your own lab data (same column names) when you have it.
