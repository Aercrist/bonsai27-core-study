PY ?= python3
.PHONY: reproduce test manifest tools report

## Regenerate every number and doc from the committed inputs (no network; seconds).
reproduce:
	$(PY) -m experiments.run_all

## Fast invariants (seconds).
test:
	$(PY) -m pytest -q tests -m "not slow"

## Rebuild the tensor manifests from the Hub (headers only; needs network).
manifest:
	$(PY) tools/fetch_gguf_manifest.py --all data/models.yaml

## Install the simulators, Yosys and the place-and-route image on a fresh machine.
tools:
	tools/bootstrap.sh

## Every document in one HTML file with navigation (docs/report.html; needs the markdown package).
report:
	$(PY) tools/build_report.py
