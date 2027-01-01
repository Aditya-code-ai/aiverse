# Tuning report · 11 June to 5 August 2019

Of 49,466 tuning posts, 3,933 came from held-out creators. All 45,533 remaining posts had ten mature results. The empirical interval uses the 10th and 90th percentiles of 438,654 eligible seen training targets.

| Mode | Estimate | Log MAE | Coverage | Mean log width |
|---|---|---:|---:|---:|
| Post | Usual and empirical range | 0.82019 | 83.03% | 2.91103 |
| Post | LightGBM and raw quantiles | 0.76626 | 79.45% | 2.47042 |
| Post | Blend and calibrated range | 0.76626 | 80.00% | 2.49823 |
| Plan | Usual and empirical range | 0.82019 | 83.03% | 2.91103 |
| Plan | LightGBM and raw quantiles | 0.79224 | 79.72% | 2.51179 |
| Plan | Blend and calibrated range | 0.78885 | 80.00% | 2.52593 |

## Frozen settings

- Post uses 100.00% LightGBM and 0.00% CatBoost, with Q̂ of 0.013906.
- Plan uses 25.28% LightGBM and 74.72% CatBoost, with Q̂ of 0.007072.

The plan diagnostic hides each target title and uses mature creator history for brief alignment. Both blend weights and interval corrections use this tuning period. These figures measure calibration on that period. Held-out performance is reported separately in test_metrics.json.
