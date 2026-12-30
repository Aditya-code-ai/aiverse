# aiverse

## Agent 3 · Campaign Auditor

Spend It Right, EnCode 2027 / Live2.ai. This package scores creator trust, checks suitability for the Budget Gaming Headset launch, and exports a fixed pool for the spending planner.

### Reproduce

Use Python 3.12, GNU Make and a virtual environment. The Makefile reads the PEP 621 dependency lists from `requirements.toml` with Python's `tomllib`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
make install
make test
make validate DATA=/path/to/youniverse
make reproduce DATA=/path/to/youniverse
```

The validation target is optional. It stops after fitting and never runs the final benchmark. Reproduction runs tests, validation, the 20 fixed test draws and all five plan dates. Repeat runs replay the same seeds. Treat the published test results as final and keep them out of model selection.

Place these six challenge files together under `data/` or the chosen directory.

- `channels_final.parquet`
- `videos_part_1.parquet` and `videos_part_2.parquet`
- `unseen_creators.json`, `topics_50.json` and `data_note_stats.json`

For a Hugging Face dataset containing those exact files at its root, run `make reproduce HF_REPO=owner/dataset`. Set `HF_TOKEN` in the environment for private access. The upstream [YouNiverse release](https://doi.org/10.5281/zenodo.4650046) from EPFL DLab (ICWSM 2021) identifies the source. The challenge subset and split markers are required.

The first run downloads the pinned Sentence Transformers [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) tokenizer and official quantized ONNX export. For offline inference set `MINILM_DIR` to a local snapshot containing `tokenizer.json` and `onnx/model_qint8_avx512_vnni.onnx` at the revision in [weights.json](agents/campaign_auditor/artifacts/weights.json). Use a Linux x86-64 CPU with AVX512 VNNI for the reference run. Reserve approximately 1 GB for the vector cache. Override its path with `CACHE=/path/to/cache`. No raw data or model binaries are committed.

### Isolation and methodology

[The loader](agents/campaign_auditor/data_loader.py) checks the manifest, dates, unique video IDs, membership and held-out markers before evaluation. It projects only the channel ID from the creator table. Detectors receive integer publication days, views and title vectors. The only performance metric is `view_count`.

| Split | Inclusive dates | Videos | Use |
| --- | --- | ---: | --- |
| Train | 2017-10-01 to 2019-06-10 | 503,273 | Earlier plan history |
| Tuning | 2019-06-11 to 2019-08-05 | 49,466 | Calibration and validation after holdout exclusion |
| Test | 2019-08-06 to 2019-09-30 | 47,333 | Final benchmark |

The strict split rule governs benchmark sampling. Validation uses 45,533 tuning videos across 1,130 creators. All 126 held-out creators are excluded, including as drift donors. Test draws use the 1,236 creators with test rows. This differs from the full-history sampling described in the accompanying execution plan. Only plan-date inference uses history across earlier split boundaries. It includes unseen creators and filters by publication date strictly before the cutoff, including for donors and activity counts. Same-day ties use video ID. Stored views are the supplied snapshot values.

### Pipeline and implementation choices

1. [Embedding cache](agents/campaign_auditor/embeddings.py) groups by split, holdout status and publication day so quantization batches cannot cross those boundaries. It hashes titles, video IDs and the model version, applies attention-masked mean pooling and L2-normalizes 384-dimensional vectors.
2. [Detectors](agents/campaign_auditor/detectors.py) scan complete 14-day windows inside the observed span with at least two posts and a nonempty complement. The maximum minimum log ratio uses the outside median and the creator's log-view MAD with a 0.25 floor. The gap score averages robust z-scores for max/span, log1p(max/(median+0.5)) and max/(p90+0.5). Frozen medians and MADs use integer median-gap buckets capped at four days, pooled fallback below 20 creators and respective scale floors 0.025, 0.12 and 0.15. Drift compares the latest five vectors with the earlier centroid. Each historical post is left out of its own reference centroid when estimating median and MAD (floor 0.04). Fewer than two reference posts give a neutral drift score.
3. [Stress tests](agents/campaign_auditor/stress_test.py) sample 50 distinct creators and assign three bursts, three deletions and four replacements without overlap. Infeasible alterations are reassigned within the sample. Replacement keeps the five publication slots and takes views and title vectors from a different creator in the lowest cosine-similarity decile. Deletion uses a continuous interval one third of the span, conditional on removing a post.
4. [Fusion](agents/campaign_auditor/fusion.py) uses population z-scores per draw and `max(w*s) + 0.15*sum(s)`. A grid search maximizes total catches on seeds 42–91 with ties resolved by proximity to unit weights. Seeds 92–111 are reserved for paired final comparisons. [Jump](agents/campaign_auditor/baselines.py) divides each post by its own preceding ten-post median, then takes the largest consecutive minimum. A positive value over zero yields infinity and zero over zero yields zero. Both methods flag ten creators with stable tie ordering.
5. [Brief fit](agents/campaign_auditor/artifacts/brief_fit.json) uses the latest ten prior titles and descriptions for keyword and safety checks and the normalized mean title vector for query similarity. A rate of at least 0.25 or cosine of at least 0.35 qualifies. Eligibility also requires SAFE status and three posts in the preceding 28 days. BLOCK takes precedence over REVIEW. Both are excluded.
6. [Plan exports](agents/campaign_auditor/evaluate.py) rank the clean cohort and the frozen eligible stress cohort separately. Risk is a descending rank percentile. The highest-risk fifth is flagged with its strongest weighted signal. Seeds 112–116 alter the nearest whole 20% of eligible creators, allocating the 3:3:4 proportions by largest remainder. Gates remain fixed across comparisons.

### Outputs

[Artifacts](agents/campaign_auditor/artifacts) include frozen weights, gap calibration, the Day 12 config, paired per-draw metrics, plan summaries and five eligible ID lists. In `outputs/`, each date has a Pydantic-validated JSONL file for all 1,256 creators, a separate eligible stress JSONL and a truth file with zero-credit multipliers. Keep truth files out of ranking inputs. Use `credited_views(views_by_creator, altered_ids)` when scoring a spending allocation. Actual budget allocation belongs to the planner.

### Reference benchmark

Mean planted creators caught among the ten flags per draw. Columns give counts out of three bursts, three deletions and four topic replacements.

| Draws | Method | Burst | Deletion | Drift | Total / 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 50 validation | Auditor | 0.78 | 1.96 | 3.28 | 6.02 |
| 50 validation | Jump | 0.82 | 0.44 | 1.24 | 2.50 |
| 20 test | Auditor | 1.00 | 2.00 | 3.45 | 6.45 |
| 20 test | Jump | 0.90 | 0.40 | 1.40 | 2.70 |

The frozen weights are 2 for burst, 2 for deletion and 4 for drift. These are synthetic alteration results. A flag is a review signal and does not establish manipulation.
