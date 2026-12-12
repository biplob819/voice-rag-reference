# Commands for the N1.1 measured run. The GPU work itself runs on Kaggle (notebooks/kaggle/n11_text_rag_baseline.ipynb).
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: test lint land deck-pdf kit-check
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
