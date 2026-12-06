# Commands for the N1.1 measured run. The GPU work itself runs on Kaggle (notebooks/kaggle/n11_text_rag_baseline.ipynb).
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: test lint land
test:
	$(TEST)
lint:
	uv run ruff check .
land:  ## check the Kaggle results zip, then land it in results/raw/ (ZIP=path; TAG=name or SHA=40-hex, default: the notebook's REPO_TAG; CHECK=1 to only check)
	$(if $(ZIP),,$(error ZIP=path/to/n11_results.zip is required))
	uv run python -m vrag.land "$(ZIP)" $(if $(SHA),--expect-sha $(SHA)) $(if $(TAG),--tag $(TAG)) $(if $(CHECK),--check)
