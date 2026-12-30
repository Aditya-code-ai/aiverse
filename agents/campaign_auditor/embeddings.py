"""CPU inference with the official Sentence Transformers MiniLM export."""

import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
GRAPH = "onnx/model_qint8_avx512_vnni.onnx"


class Encoder:
    def __init__(self):
        def resolve(file):
            if root := os.getenv("MINILM_DIR"):
                return str(Path(root) / file)
            return hf_hub_download(MODEL, file, revision=REV)

        self.tokenizer = Tokenizer.from_file(resolve("tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=256)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            resolve(GRAPH), opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        tokens = [t.ids for t in self.tokenizer.encode_batch(texts)]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        result = np.empty((len(tokens), 384), np.float32)
        for start in range(0, len(order), 64):
            idx = order[start : start + 64]
            ids = np.zeros((len(idx), len(tokens[idx[-1]])), np.int64)
            for j, i in enumerate(idx):
                ids[j, : len(tokens[i])] = tokens[i]
            mask = (ids != 0).astype(np.int64)
            hidden = self.session.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(1)
            result[idx] = pooled / np.maximum(
                np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12
            )
        return result

    def cached(self, frame, folder):
        # Dynamic quantization shares activation ranges within a batch. Keep days separate.
        from concurrent.futures import ThreadPoolExecutor

        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)

        def day(group):
            group = group.sort_values("video_id")
            key = hashlib.sha256((REV + GRAPH + "v2").encode())
            for vid, title in zip(group.video_id, group.title):
                key.update((vid + "\0" + title + "\0").encode())
            path = folder / (key.hexdigest() + ".npy")
            if not path.exists():
                tmp = path.with_suffix(f".{os.getpid()}.npy")
                np.save(tmp, self.encode(group.title.tolist()))
                tmp.replace(path)
            return group.index, np.load(path)

        with ThreadPoolExecutor(max_workers=8) as pool:
            groups = frame.groupby(
                ["split", "is_unseen_creator", "upload_date"], sort=False
            )
            yield from pool.map(day, (g for _, g in groups))
