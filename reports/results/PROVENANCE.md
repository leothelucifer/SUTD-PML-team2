# Results from AWS

Collected by the `collect-results` workflow from the private artifact bucket. Aggregate outputs only: no model, no patient-level files, no ward replays.

| | |
|---|---|
| Pipeline run | `eaa61476-d79a-4c48-b5a3-381996539225` |
| Model version | 8 |
| Collected | 2026-12-03 08:25 UTC |
| Commit | 9d43e6e809e9f0d5f42bc71365c758719d5f88d3 |
| Workflow run | https://github.com/leothelucifer/SUTD-PML-team2/actions/runs/47065995593 |
| Approved by | `arn:aws:sts::<aws-account>:assumed-role/sepsis-dev-EcsPlatform-139JU3M93UX-ApproverTaskRole-BzYRn4YD1v8N/d79de1747f004a46abde1a1787259d9a` |
| Reviewed by | `leothelucifer` |
| Frozen evaluation at | `2026-12-03T07:27:34+00:00` |

## Files

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `reports/results/FIGURES.md` | 2959 | `5d94fe5964c6cd22…` |
| `reports/results/environment.json` | 288 | `6f181df8657a2342…` |
| `reports/results/feature_importance.csv` | 3516 | `02a05d90a9920502…` |
| `reports/results/feature_importance.md` | 1604 | `24ca9d6304561a75…` |
| `reports/results/fig_calibration.png` | 96397 | `ad8bf8106113afb1…` |
| `reports/results/fig_confusion.png` | 89023 | `c7fa3b388549c941…` |
| `reports/results/fig_feature_importance.png` | 97999 | `669ab2bdb0afa480…` |
| `reports/results/fig_metrics_bars.png` | 68366 | `9b82f908a6425f44…` |
| `reports/results/fig_pr_curves.png` | 143573 | `cd68aaa6d23650ce…` |
| `reports/results/fig_threshold_tradeoff.png` | 97056 | `d52f83011e6e7e22…` |
| `reports/results/fig_tuning.png` | 144327 | `6e569939965c4192…` |
| `reports/results/figures_manifest.json` | 5655 | `9d9ae3d05e48fba9…` |
| `reports/results/metrics_table.csv` | 2445 | `968142e3db8a7002…` |
| `reports/results/metrics_table.md` | 1344 | `cfe400b025d44e6d…` |
| `reports/results/monitoring/metrics.json` | 6438 | `a90bf666cbbac60e…` |
| `reports/results/registry.json` | 350 | `c1f13f131bba5bf0…` |
| `reports/results/run/candidate_details.json` | 2285 | `6def1888e47536ae…` |
| `reports/results/run/config.json` | 9355 | `32e24c4c07a7ba5d…` |
| `reports/results/run/extreme_value_review_train.csv` | 504 | `954018e9bd0c6d97…` |
| `reports/results/run/manifest.json` | 1646 | `b6d70e113aa3ddd2…` |
| `reports/results/run/run_metadata.json` | 1548 | `37509629dc278047…` |
| `reports/results/run/selection_metrics.json` | 27503 | `997ead10f048e04a…` |
| `reports/results/run/validation_models.csv` | 1460 | `9cc35b01adedea8c…` |
| `reports/results/subgroup_table.csv` | 3047 | `953109dea8ebe733…` |
| `reports/results/subgroup_table.md` | 1998 | `8c2635dffcfec34a…` |
| `reports/results/tuning/tuned_models.toml` | 1410 | `261fe19af590aeb6…` |
| `reports/results/tuning/tuning_best.json` | 3032 | `43a44e684a37290d…` |
| `reports/results/tuning/tuning_results.csv` | 5342 | `5bb404ac314f1360…` |
| `reports/results_test/evaluation_metrics.json` | 2670 | `a6355148e40c4aff…` |

## Skipped on purpose

| S3 key | Why |
|---|---|
| `reports/eaa61476-d79a-4c48-b5a3-<aws-account>/fig_failure_examples.png` | individual stays: opt in with --include-failure-examples |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/publish/model/publish.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/calibration.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/feature_importance.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/metrics.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/mlflow_run.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/model.joblib` | never copied (model.joblib: patient-level, executable or a replay) |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/replay.html` | never copied (replay.html: patient-level, executable or a replay) |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/FIGURES.md` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/environment.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/feature_importance.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/feature_importance.md` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_calibration.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_confusion.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_failure_examples.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_feature_importance.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_metrics_bars.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_pr_curves.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_threshold_tradeoff.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/fig_tuning.png` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/figures_manifest.json` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/metrics_table.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/metrics_table.md` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/subgroup_table.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/report/subgroup_table.md` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/split_manifest.csv` | never copied (split_manifest: patient-level, executable or a replay) |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/validation_predictions.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/validation_scores.csv` | not on the allowlist |
| `training-output/eaa61476-d79a-4c48-b5a3-<aws-account>/training/model/validation_threshold_sweep.csv` | not on the allowlist |
