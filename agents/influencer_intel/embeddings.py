"""Mean pooled, unit normalized sentence-transformers/all-MiniLM-L6-v2."""

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

BRIEF = "Budget Gaming Headset | Launch Awareness | Students | Gaming, Technology Reviews | Avoid violent or adult content"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def encode(titles, local=None):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    hashes = {
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    }

    def resolve(name):
        file = (
            str(Path(local) / Path(name).name)
            if local
            else hf_hub_download(MODEL, name)
        )

        with open(file, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"Changed MiniLM asset: {name}")
        return file

    tok = Tokenizer.from_file(resolve("tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.no_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 7
    sess = ort.InferenceSession(
        resolve("onnx/model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    for start in range(0, len(titles), 20000):
        tokens = [x.ids for x in tok.encode_batch(titles[start : start + 20000])]
        out = np.empty((len(tokens), 384), np.float32)
        order = np.argsort(list(map(len, tokens)))
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            ids = np.zeros((len(idx), len(tokens[idx[-1]])), np.int64)
            mask = np.zeros_like(ids)
            for j, k in enumerate(idx):
                ids[j, : len(tokens[k])] = tokens[k]
                mask[j, : len(tokens[k])] = 1
            args = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            h = sess.run(None, {a.name: args[a.name] for a in sess.get_inputs()})[0]
            h *= mask[:, :, None]
            v = h.sum(axis=1)
            out[idx] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        print("Encoded", start + len(out), flush=True)
        yield out


def cache_titles(df, path, local=None):
    path = Path(path)
    if not path.exists():
        arr = np.vstack(list(encode([BRIEF] + df["title"].to_list(), local)))
        temp = path.with_suffix(".partial")
        pl.DataFrame(
            {"video_id": ["__brief__"] + df["video_id"].to_list(), "embedding": arr}
        ).write_parquet(temp)
        temp.replace(path)
        del arr
    table = pl.read_parquet(path)
    if table["video_id"][1:].to_list() != df["video_id"].to_list():
        raise ValueError("Embedding order mismatch")
    a = table["embedding"].to_numpy()
    return a[1:], a[0]
