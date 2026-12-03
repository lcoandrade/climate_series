.PHONY: install test variables stations run run-fast run-test clean

CONFIG ?= config/paper.yaml

# Creates .venv with the exact versions of uv.lock
install:
	uv sync

test:
	uv run pytest -q

# Variables available in the input files
variables:
	uv run climate-series variables --config $(CONFIG)

# Table of input files (coordinates, grid cell, mean of each variable)
stations:
	uv run climate-series stations --config $(CONFIG)

# All analyses. The Lyapunov step takes most of the time.
run:
	uv run climate-series run --config $(CONFIG)

# Same as above, without the Lyapunov exponent.
run-fast:
	uv run climate-series run --config $(CONFIG) --skip-lyapunov

# Quick check of the whole pipeline with one year of data (1984).
run-test:
	uv run climate-series run --config $(CONFIG) --start 1984-01-01 --end 1984-12-31 --output results/test

clean:
	rm -rf results
