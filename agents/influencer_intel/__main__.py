import hashlib
from argparse import ArgumentParser
from pathlib import Path

from .audit import audit
from .baselines import archive, read_archive
from .data_loader import load
from .embeddings import BRIEF, cache_titles
from .evaluate import evaluate
from .features import History
from .predict import Predictor, bind_frozen, export
from .train import dump, train


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "stage", choices=["validate", "encode", "llm", "train", "plan", "test", "post"]
    )
    parser.add_argument("--data", default="data")
    parser.add_argument("--repo")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).parent / "artifacts"
    )
    parser.add_argument(
        "--mini", help="Local MiniLM directory with model.onnx and tokenizer.json"
    )
    parser.add_argument("--gguf")
    parser.add_argument("--freeze", help="Git SHA of the frozen model commit")
    a = parser.parse_args()
    df = load(a.data, a.repo, a.cache)
    h = History(df)
    a.root.mkdir(exist_ok=True, parents=True)
    if a.stage == "validate":
        report = audit(h)
        dump(a.root / "data_audit.json", report)
        print(report)
        return
    llm = a.root / "llm_baseline_200.jsonl"
    if a.stage == "llm":
        if not llm.exists():
            archive(h, llm, a.gguf)
        read_archive(h, llm)
        return
    fingerprint = hashlib.sha256(BRIEF.encode())
    fingerprint.update(
        df.select("video_id", "title").hash_rows(seed=42).to_numpy().tobytes()
    )
    emb, brief = cache_titles(
        df, a.cache / f"{fingerprint.hexdigest()}.parquet", a.mini
    )
    if a.stage == "encode":
        return
    if a.stage == "train":
        train(h, emb, brief, a.root)
        return
    bind_frozen(h, emb, a.root)
    if a.stage == "plan":
        export(h, a.root)
    if a.stage == "post":
        with (a.root / "post.jsonl").open("w") as out:
            for item in Predictor(a.root, "post").records(h):
                print(item.model_dump_json(), file=out)
    if a.stage == "test":
        if not a.freeze:
            parser.error("--freeze is required for the final test")
        evaluate(h, a.root, a.freeze)


if __name__ == "__main__":
    main()
