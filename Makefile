.PHONY: install lint format

install:
	pip install -e ".[dev]"

lint:
	ruff check src scripts

format:
	ruff format src scripts
