"""ct2-transformers-converter with GPTQModel imported first (it cannot be imported on the meta device)."""
import gptqmodel  # noqa: F401
from ctranslate2.converters.transformers import main

main()
