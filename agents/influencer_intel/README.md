# Influencer Intel · ii_youniverse_v1.0_frozen

The five `artifacts/plan_YYYY-MM-DD.jsonl` files are the handoff. Each contains one locked-schema forecast per creator. No campaign filtering, spending decisions, trend scoring or auditing occurs here.

## Reproduce with Python 3.12

Run from this directory in an isolated environment. This package has its own dependencies and does not use the repository-level environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -c 'import subprocess,sys,tomllib; subprocess.check_call([sys.executable,"-m","pip","install","--extra-index-url","https://abetlen.github.io/llama-cpp-python/whl/cpu",*tomllib.load(open("requirements.toml","rb"))["project"]["dependencies"]])'
make check
make validate DATA=/path/to/export
make reproduce DATA=/path/to/export ROOT=.cache/reproduction
```

Use `HF_REPO=owner/dataset` for any missing inputs at the root of the frozen Hugging Face dataset. Local files take precedence. Supply both `videos_part_1.parquet` and `videos_part_2.parquet`, `channels_final.parquet` or `rate_card.parquet`, `unseen_creators.json`, `topics_50.json` and `data_note_stats.json`. Download suffixes such as `(1)` are accepted. Only the channel ID is read from channel metadata.

Individual targets are `validate`, `encode`, `llm`, `train`, `plan`, `post` and `test`. To use the checked-in models, run `make plan DATA=/path/to/export` or `make post DATA=/path/to/export`. Post output follows eligible rows sorted by channel, date and video ID. The model schema deliberately omits the video ID. `test` reads the freeze SHA from Git or accepts `FREEZE=<commit>`. Use a clean output directory for a new training run. An existing 200-answer archive is checked against the exact sample and reused.

The CPU encoder uses the official FP32 ONNX export of all-MiniLM-L6-v2, masked mean pooling and L2 normalization. Pass `MINI=/directory` containing `model.onnx` and `tokenizer.json` and `GGUF=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf` for offline execution. File hashes are checked. The Polars cache holds derived videos and title embeddings locally. Raw datasets, large transient caches and third-party weights are excluded from Git.

## Frozen data boundaries

| Partition | Raw | Held out | Scored or fitted with 10 prior posts |
|---|---:|---:|---:|
| Train | 503,273 | 47,011 | 438,654 |
| Tune | 49,466 | 3,933 | 45,533 |
| Test | 47,333 | 3,640 | 47,333 |

The 126 IDs must match the seed-42 file digest and every row flag. The fixed encoder can transform any title independently. SVD fits on all 456,262 seen training titles. Both regressors, both quantile models, the empirical range, the publication classifier and the three-post branch exclude held-out creators. Blending minimizes tuning MAE by weighted median. Split CQR uses the ordered score at rank `ceil(0.8 * (n + 1))` on seen tuning examples. Test outcomes never select model settings.

- A prediction at day t can use final views through t minus seven days inclusive. Legal prior history can cross a calendar split. Target rows stay in their own splits. Same-day ties use ascending video ID. All timestamps in this export are midnight, so hour features are constant.
- Rolling counts cover the last 7, 28 or 56 days ending at the maturity cutoff. Age is measured from t. Zero denominators in historical ratios use a floor of one. The specified target and inverse use the exact plus-one transforms.
- Post mode uses the known title. Plan mode fits separate copies of the same estimators on historical post dates with target title features withheld. Brief cosine uses the mean of the latest ten mature title vectors. The plan date supplies calendar features. This estimates views conditional on posting. The separate publication probability is never multiplied into expected views.
- Publication training uses weekly anchors with the full 28-day label window inside training. The two inputs are mature 28-day count and inverse one plus the coefficient of variation of the last nine interpost gaps. The label is at least one upload in [t, t+28 days).
- The report-only cold model sees the current known title, calendar and last three mature posts. It predicts relative to their median. Subtracting logs with this common reference cancels in absolute error, so comparisons use the same log-view error without exposing the ten-post median to the cold model.
- The local Qwen baseline uses greedy, integer-constrained responses on 100 seen and 100 unseen test posts. Sampling uses NumPy seed 42. Each prompt includes only instructions, title, date and ten previous counts. Titles are reproduced as provided. No channel metadata is added.
- Each plan record reports calibrated quantiles and two local drivers by absolute, blend-weighted native TreeSHAP contribution. These are signed contributions to log predictions. They are not causal estimates.
- `tuning_metrics.json` reports in-sample calibration diagnostics. `test_metrics.json` records the freeze commit, post benchmark, error tails and paired 95% confidence intervals from 1,000 creator resamples. Positive gains favor the agent. A win requires a strictly positive lower endpoint. The width comparison additionally requires 75–85% coverage.
