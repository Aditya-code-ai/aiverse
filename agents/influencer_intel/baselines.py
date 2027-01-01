"""Sampling is independent of target outcomes. Keep raw completions for audit."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .splits import SEED

LLM = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def empirical(y_train):
    return np.quantile(y_train, [0.1, 0.9])


def usual(y):
    return np.zeros_like(y)


def sample(h):
    idx, t, end = h.posts("test")
    rng = np.random.default_rng(SEED)
    for flag in (False, True):
        for r in rng.choice(np.flatnonzero(h.held[idx] == flag), 100, replace=False):
            title = h.df["title"][int(idx[r])]
            views = h.views[end[r] - 10 : end[r]].astype(int).tolist()
            day = str(t[r].astype("datetime64[D]"))
            prompt = (
                "<|im_start|>user\nEstimate the view count of this YouTube video. "
                "Return only a nonnegative integer.\n"
                f"Title: {title}\nPublish date: {day}\nPrevious ten view counts (oldest first): {views}"
                "<|im_end|>\n<|im_start|>assistant\n"
            )
            yield int(r), prompt


def archive(h, path, local=None):
    from llama_cpp import Llama, LlamaGrammar

    if local is None:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(LLM, FILE)
    with open(local, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db":
        raise ValueError("Unexpected baseline weights")
    model = Llama(
        model_path=str(local),
        n_ctx=1024,
        n_threads=2,
        n_threads_batch=2,
        seed=SEED,
        verbose=False,
    )
    grammar = LlamaGrammar.from_string(
        'root ::= "0" | [1-9] [0-9]{0,11}', verbose=False
    )
    tmp = Path(path).with_suffix(".partial")
    with tmp.open("w") as out:
        for r, prompt in sample(h):
            answer = model(prompt, temperature=0, max_tokens=14, grammar=grammar)[
                "choices"
            ][0]["text"]
            int(answer)
            print(
                json.dumps(
                    {"model": LLM + "/" + FILE, "prompt": prompt, "response": answer},
                    ensure_ascii=False,
                ),
                file=out,
                flush=True,
            )
    tmp.replace(path)


def read_archive(h, path):
    entries = [json.loads(line) for line in Path(path).read_text().splitlines()]
    rows = []
    for (r, p), entry in zip(sample(h), entries, strict=True):
        if entry["prompt"] != p or entry["model"] != LLM + "/" + FILE:
            raise ValueError("Baseline sample mismatch")
        rows.append((r, int(entry["response"])))
    return np.asarray(rows).T
