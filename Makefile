PY ?= python3
.PHONY: test manifest tools

## Fast invariants (seconds).
test:
	$(PY) -m pytest -q tests -m "not slow"

## Rebuild the tensor manifests from the Hub (headers only; needs network).
manifest:
	$(PY) tools/fetch_gguf_manifest.py --all data/models.yaml

## Install the simulators, Yosys and the place-and-route image on a fresh machine.
tools:
	tools/bootstrap.sh
