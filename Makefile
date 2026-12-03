# Rebuild everything:   make setup data all
# Individual steps:     make access | model | notebooks | test
PY ?= .venv/bin/python
# r5py needs Java 21: helpers/durham_access.py finds Homebrew openjdk@21, or set R5PY_JAVA_HOME

NOTEBOOKS = durham_small_homes.ipynb durham_access_model.ipynb \
            arlington_analysis/arlington_baseline.ipynb arlington_analysis/durham_backtest.ipynb \
            arlington_analysis/arlington_feasibility.ipynb arlington_analysis/arlington_lot_costs.ipynb \
            arlington_analysis/arlington_forecast.ipynb

.PHONY: setup data access model notebooks test all clean-cache

setup:                       ## create .venv and install pinned packages
	python3.12 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:                        ## download raw inputs (see data/README.md)
	$(PY) scripts/fetch_data.py

access:                      ## r5py travel times -> cache/access.parquet
	$(PY) -m helpers.durham_access

model:                       ## hexagon development model -> outputs/model/
	$(PY) -m helpers.durham_devmodel

notebooks:                   ## execute every notebook in place
	$(PY) scripts/run_notebooks.py $(NOTEBOOKS)

test:
	$(PY) -m unittest discover tests -v

all: access model notebooks test

clean-cache:                 ## force everything to rebuild from raw data
	rm -rf cache arlington_analysis/cache
