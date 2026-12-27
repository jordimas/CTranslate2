"""Quantize a model with GPTQModel AWQ. Usage: quantize.py SOURCE OUTPUT {gemm,gemv}"""
import sys
from pathlib import Path

from gptqmodel import GPTQModel, AWQConfig, CalibrationConfig

source, output, fmt = sys.argv[1:4]
# Calibration text: paragraphs from the repository documentation.
texts = [p.strip() for f in sorted(Path("docs").glob("*.md"))
         for p in f.read_text().split("\n\n") if len(p.strip()) > 300][:64]
config = AWQConfig(bits=4, group_size=128, format=fmt, sym=False)
model = GPTQModel.load(source, config, device="cpu")
model.quantize(CalibrationConfig(dataset=texts))
model.save(output)
