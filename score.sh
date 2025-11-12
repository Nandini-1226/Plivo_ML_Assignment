#!/usr/bin/env bash
set -e

# Resolve Python executable: prefer a local .venv if present (works for PowerShell or Git Bash)
if [ -d ".venv" ]; then
	# Windows venv layout
	if [ -x ".venv/Scripts/python.exe" ]; then
		PYTHON_BIN=".venv/Scripts/python.exe"
	# POSIX venv layout
	elif [ -x ".venv/bin/python" ]; then
		PYTHON_BIN=".venv/bin/python"
	else
		PYTHON_BIN="python"
	fi
else
	PYTHON_BIN="python"
fi

# 1) Export and quantize DistilBERT to ONNX (first run only)
# $PYTHON_BIN -m src.export_onnx --model distilbert-base-uncased --max_length 64 --out models/distilbert-base-uncased.onnx --quant_out models/distilbert-base-uncased.int8.onnx

# 2) Run pipeline
$PYTHON_BIN run_pipeline.py --onnx models/distilbert-base-uncased.int8.onnx

# 3) Evaluate metrics
$PYTHON_BIN evaluate.py --pred out/corrected.jsonl --gold data/gold.jsonl --names data/names_lexicon.txt

# 4) Measure latency
# Quick local sanity check (fast): fewer runs/warmup and controlled threading.
# Adjust OMP/BLAS thread counts to match your CPU's physical cores (or set to 1 for single-core).
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OMP_WAIT_POLICY=passive

$PYTHON_BIN measure_latency.py --onnx models/distilbert-base-uncased.int8.onnx --runs 20 --warmup 5

