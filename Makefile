PYTHON ?= python3
VENV ?= .venv-paper
OUTPUT ?= output
DATA ?= data/dyadic

VENV_PYTHON = $(VENV)/bin/python
FIGURE_DEPS = $(VENV)/.figure-dependencies
MPL_CACHE = $(abspath $(VENV)/matplotlib-cache)

.PHONY: all figures small

all: figures

figures: $(FIGURE_DEPS)
	# Keep macOS metadata sidecars out of Matplotlib's style scan on removable drives.
	mkdir -p "$(VENV)/appledouble"
	"$(VENV_PYTHON)" -c 'import sysconfig; from pathlib import Path; styles = Path(sysconfig.get_path("purelib")) / "matplotlib/mpl-data/stylelib"; archive = Path("$(VENV)/appledouble"); [path.replace(archive / path.name) for path in styles.glob("._*.mplstyle")]'
	MPLCONFIGDIR="$(MPL_CACHE)" "$(VENV_PYTHON)" analysis/regenerate_paper_figures.py --data "$(DATA)" --output "$(OUTPUT)/reproduced"

$(VENV_PYTHON):
	"$(PYTHON)" -m venv "$(VENV)"

$(FIGURE_DEPS): requirements-figures.txt $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m pip install -r requirements-figures.txt
	touch "$@"

small: $(VENV_PYTHON)
	mkdir -p "$(OUTPUT)/small"
	@set -e; run_dir=$$(mktemp -d "$(OUTPUT)/small/run.XXXXXX"); \
	"$(VENV_PYTHON)" run_dyadic_contests.py --dry-run --assessment-mode all-three \
		--opponent-opening attack --contests 3 --replicates 1 --output "$$run_dir/contests.jsonl"; \
	"$(VENV_PYTHON)" analysis/plot_dyadic.py "$$run_dir/contests.jsonl" --output "$$run_dir/plots"
