import os, re
from pathlib import Path
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from gptqmodel.models.auto import MODEL_MAP

src = Path("python/ctranslate2/converters/transformers.py").read_text()
by_class = {v: k for k, v in CONFIG_MAPPING_NAMES.items()}
blocks = re.findall(r'@register_loader\("(\w+)"\)\nclass (\w+)\(([\w.]*)\)', src)
ports = Path("build/gptq-e2e/venv/lib/python3.12/site-packages/gptqmodel/models/ports/native")
low = {k.lower(): v for k, v in MODEL_MAP.items()}
for config, cls, base in blocks:
    mt = by_class.get(config, config.replace("Config", "").lower())
    q = low.get(mt.lower())
    hook = bool(q) and callable(getattr(q, "checkpoint_key_for_save", None))
    print(config, cls, base, mt, q.__name__ if q else "-", "port" if (ports / mt).is_dir() else "-", "hook" if hook else "-")
