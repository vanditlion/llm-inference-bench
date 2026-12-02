PY ?= python

.PHONY: setup selftest models models-small bench report clean

setup:            ## one-time install (venv, deps, llama.cpp)
	bash scripts/setup_mac.sh

selftest:         ## run the full pipeline against a fake server, no model needed
	$(PY) -m bench.run --config configs/mock.yaml && $(PY) -m bench.report latest

models:           ## download Qwen2.5-1.5B (fp16 / int8 / 4-bit, GGUF + MLX)
	$(PY) scripts/download_models.py --size 1.5b

models-small:     ## smaller 0.5B models for 8 GB Macs
	$(PY) scripts/download_models.py --size 0.5b

bench:            ## run the real sweep (close other heavy apps first)
	$(PY) -m bench.run --config configs/experiments.yaml && $(PY) -m bench.report latest

report:           ## rebuild charts for the latest run
	$(PY) -m bench.report latest
