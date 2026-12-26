"""GPTQModel runtime adapter for the T4 AWQ request benchmark."""

import time
from importlib.metadata import version


def load_gptqmodel(model_dir, stops):
    import torch
    from gptqmodel import GPTQModel
    from gptqmodel.utils.backend import BACKEND
    from transformers.generation.streamers import BaseStreamer

    device = torch.device("cuda:0")
    engine = GPTQModel.load(
        str(model_dir), device=str(device), dtype=torch.float16,
        backend=BACKEND.AWQ_EXLLAMA_V2,
    )
    engine.model.eval()
    kernels = sorted({
        type(module).__name__
        for module in engine.model.modules()
        if hasattr(module, "qweight")
    })
    if not kernels:
        raise RuntimeError("GPTQModel loaded no packed linear layers")
    if any(parameter.device != device for parameter in engine.model.parameters()):
        raise RuntimeError("GPTQModel did not load all model parameters on CUDA")
    print(f"GPTQModel packed linear kernels: {', '.join(kernels)}", flush=True)
    pad_id = engine.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = stops[0]
    stop_ids = set(stops)

    class TokenTimings(BaseStreamer):
        def __init__(self, size):
            self.output = [[] for _ in range(size)]
            self.first = [None] * size
            self.finished = [None] * size
            self.prompt_pending = True

        def put(self, value):
            if self.prompt_pending:
                self.prompt_pending = False
                return
            timestamp = time.perf_counter()
            for index, token in enumerate(value.tolist()):
                if self.finished[index] is not None:
                    continue
                if self.first[index] is None:
                    self.first[index] = timestamp
                self.output[index].append(token)
                if token in stop_ids:
                    self.finished[index] = timestamp

        def end(self):
            timestamp = time.perf_counter()
            self.finished = [end if end is not None else timestamp for end in self.finished]

    def generate(batch, count):
        width = max(map(len, batch))
        inputs = torch.tensor(
            [[pad_id] * (width - len(ids)) + ids for ids in batch], device=device
        )
        attention_mask = torch.tensor(
            [[0] * (width - len(ids)) + [1] * len(ids) for ids in batch], device=device
        )
        timings = TokenTimings(len(batch))
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        engine.generate(
            inputs=inputs, attention_mask=attention_mask, max_new_tokens=count,
            eos_token_id=stops, pad_token_id=pad_id, do_sample=False, num_beams=1,
            repetition_penalty=1.0, return_dict_in_generate=False, use_cache=True,
            streamer=timings,
        )
        torch.cuda.synchronize(device)
        completed = time.perf_counter()
        if any(not ids for ids in timings.output):
            raise RuntimeError("GPTQModel did not stream output tokens for every request")
        return started, completed, list(zip(timings.output, timings.first, timings.finished))

    return version("gptqmodel"), generate, kernels
