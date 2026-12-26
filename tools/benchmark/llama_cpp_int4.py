"""llama-server runtime adapter for the T4 request benchmark."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener


def load_llama_cpp(url, version, stops):
    opener = build_opener(ProxyHandler({}))
    workers = ThreadPoolExecutor(max_workers=8)

    def completion_request(prompt, count, stream):
        body = {
            "prompt": prompt,
            "n_predict": count,
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "stream": stream,
            "return_tokens": True,
            "cache_prompt": False,
        }
        return Request(
            f"{url}/completion", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )

    def generate_request(prompt, count):
        output_ids = []
        first = None
        with opener.open(completion_request(prompt, count, True), timeout=60) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                timestamp = time.perf_counter()
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                tokens = event.get("tokens", [])
                if tokens and first is None:
                    first = timestamp
                output_ids.extend(tokens)
                if not event.get("stop"):
                    continue
                if event["truncated"] or event["timings"]["prompt_n"] != len(prompt):
                    raise RuntimeError("llama-server did not evaluate the complete prompt")
                return output_ids, first or timestamp, timestamp, event
        raise RuntimeError("llama-server closed the stream before completion")

    def generate(batch, count):
        started = time.perf_counter()
        rows = list(workers.map(generate_request, batch, [count] * len(batch)))
        completed = time.perf_counter()
        results = []
        for prompt, (ids, first, end, event) in zip(batch, rows):
            expected = event["timings"]["predicted_n"]
            if len(ids) != expected:
                # SSE omits tokens that leave an incomplete UTF-8 character.
                # Replay outside the timed interval to record the full token IDs.
                with opener.open(completion_request(prompt, count, False), timeout=60) as response:
                    replay = json.load(response)["tokens"]
                replay_iter = iter(replay)
                if len(replay) != expected or not all(token in replay_iter for token in ids):
                    raise RuntimeError("llama-server replay disagreed with the streamed completion")
                ids = replay
            if event["stop_type"] == "eos" and (not ids or ids[-1] not in stops):
                raise RuntimeError(f"Unexpected llama-server stop after tokens {ids[-4:]}")
            results.append((ids, first, end))
        return started, completed, results

    return version, generate, workers.shutdown
