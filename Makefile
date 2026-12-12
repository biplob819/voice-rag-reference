# Commands for this repo. The GPU runs happen in the Kaggle notebooks (notebooks/kaggle/), one session at a time;
# everything readers see rebuilds here from the committed results, on CPU, with no network.
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: test lint land deck-pdf kit-check site docs diagrams all-local check walkthrough screenshots
test:
	$(TEST)
lint:
	uv run ruff check --no-cache .
land:  ## check the Kaggle results zip, then land it in results/raw/ (ZIP=path; TAG=name or SHA=40-hex, default: the notebook's REPO_TAG; CHECK=1 to only check)
	$(if $(ZIP),,$(error ZIP=path/to/n11_results.zip is required))
	uv run python -m vrag.land "$(ZIP)" $(if $(SHA),--expect-sha $(SHA)) $(if $(TAG),--tag $(TAG)) $(if $(CHECK),--check)

deck-pdf:  ## the workshop deck as a PDF (not committed): Marp CLI 4.5.1 through npx; needs Node and a local Chrome, Edge or Firefox
	npx --yes @marp-team/marp-cli@4.5.1 docs/workshop/deck.md --pdf --allow-local-files -o docs/workshop/deck.pdf

kit-check:  ## the reference kit's checks: numbers trace to results/, links, pinned compose images, plain words
	uv run python -m vrag.kit check

site:  ## the dashboard (site/index.html) and its derived numbers, from committed results
	uv run python -m vrag.site build

docs:  ## README.md, docs/case-study.md and portfolio.yml, rendered from the derived numbers
	uv run python -m vrag.docs build

diagrams:  ## docs/assets/system-design.svg, architecture.svg and dataflow.svg
	uv run python -m vrag.diagrams build

all-local: site docs diagrams

check:  ## every generated file equals a fresh build from the committed results (CI runs this)
	uv run python -m vrag.site check
	uv run python -m vrag.docs check
	uv run python -m vrag.diagrams check
	uv run python -m vrag.kit check

walkthrough:  ## docs/assets/walkthrough.gif, recorded on the laptop with Pillow pinned (no GPU, no paid call)
	uv run --no-project --with pillow==13.0.0 python scripts/walkthrough.py

screenshots:  ## the portfolio screenshots, cut from the built dashboard with headless Chrome and Pillow pinned
	uv run --no-project --with pillow==13.0.0 python scripts/screenshots.py
