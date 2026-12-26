# COSTA-KD

Reproducibility materials for **Cross-site coastal land-cover mapping from high-resolution UAV RGB imagery using appearance-stable multi-teacher knowledge distillation**.

This package lets readers recalculate segmentation scores and paired comparisons from per-image confusion counts and fold totals. The fixed split uses one training site, two development sites and a challenge set of 80 patches from two held-out sites. The five site rotations and the LoveDA experiment have separate evaluation protocols. See [Data access and scope](DATA_ACCESS.md) for what the counts may reveal and the restrictions on source data.

## Public data and access

| Material | Availability | Terms |
|---|---|---|
| Verification and training software | Included | [MIT](LICENSE) |
| [Experimental statistics](#find-a-result) | Included, with five-site rotation reported by fold | [CC BY 4.0](DATA_TERMS.md) |
| [20 de-identified UAV images and matching masks](samples/README.md) | Included as 20 paired 1024 × 1024 PNG examples with a class key | [CC BY 4.0](DATA_TERMS.md) |
| Other UAV images and labels | [Apply to the Institute](DATA_ACCESS.md#requesting-additional-uav-data) | Institutional review determines what can be provided. Access to the complete dataset is not guaranteed. |

No application is required to use the public materials. The statistical checks run independently of the image collection.

## Quick start

Run the following from the repository root. Use a clean copy for checking the distribution. For numerical work, activate a separate Python 3.9 or 3.11 environment. The standard-library file check works before installation. Installing NumPy requires a package source or a cached wheel. The calculations then run offline on a CPU.

```sh
python -B analysis/check_files.py --release
python -m pip install -r requirements.txt
python -B analysis/verify.py
```

The first command checks SHA-256 digests, the allowlist and common disclosure indicators. It also checks the 20 PNG pairs for dimensions, channel layout, mask values and unexpected metadata. It rejects extra files, including bytecode caches and local training inputs. In a private training copy, omit `--release` to check only the listed files. The check covers the current working tree. It cannot authenticate the publisher, inspect Git history or establish permission to release data.

A successful numerical run reports **1,541 values from 55 evaluation runs and 39 perturbation conditions**. The inputs include 22,494 per-image matrices and ten fold totals. The program checks pairing and label support where per-image data exist, verifies run scores and selection records, and compares results with [expected/metrics.csv](expected/metrics.csv). That file is a regression reference derived from the calculations. It provides no independent evidence about training or checkpoint identity. A failed check exits with an error. The analysis writes no output files.

| To inspect | Command | Interpretation |
|---|---|---|
| Fixed UAV test | `python -B analysis/verify.py --fixed-summary` | Site, Macro and pooled mIoU for five methods, with paired differences, means and sample SDs. |
| Every score and archived interval | `python -B analysis/verify.py --all` | Look up the metric names below. Values retain more precision than the tables. |
| A new set of paired draws | `python -B analysis/verify.py --bootstrap` | 10,000 replicates in the distributed order. The 56 `repeat/` endpoints can differ from `archive/` because the image order changed. |
| Synthetic model checks | [Training instructions](TRAINING.md) | Optional training dependencies, no private data. |

For an alternative NumPy environment, run `conda env create -f environment.yml`, then `conda activate costa-kd-analysis`. Use the same analysis commands and skip the pip installation. If a checksum fails, return to a clean copy before interpreting scores.

### Main checks

| Comparison | Evaluation set | Quantity | Value |
|---|---|---|---:|
| Supervised student (A0) | Fixed UAV test | Pooled mIoU, mean ± SD | 60.02 ± 0.23% |
| COSTA-KD (A5) | Fixed UAV test | Pooled mIoU, mean ± SD | 62.72 ± 0.19% |
| A5 minus A0 | Fixed UAV test | Within-seed difference | +2.69 ± 0.20 pp |
| A5 minus mean-only routing (A5b) | Fixed UAV test | Within-seed difference | +5.98 ± 1.24 pp |
| A5 minus routing without the joint candidate (A5c) | Fixed UAV test | Within-seed difference | +5.33 ± 1.28 pp |
| COSTA-KD minus A0 | Five site rotations | Equal-site mean / pooled difference | +4.21 / +2.52 pp |
| COSTA-KD minus A0 | LoveDA official validation | Within-seed difference after retraining | +1.65 ± 0.32 pp |

Here pp denotes percentage points. For the five fixed-coefficient methods in Tables 2, 3 and 4 (panel A), sum the confusion matrices within each site (40 patches) or across the test set (80 patches) before scoring. Macro gives equal weight to the two site mIoUs. Compute paired differences within each seed, then take the mean and sample SD across seeds 42, 427 and 3407. Round only the final displayed results to two decimal places. Subtracting the displayed A0 mean from the displayed A5 mean would change the last digit of the paired estimate.

## Find a result

| Paper | Input files | How to read the output |
|---|---|---|
| Tables 1–4 (split sizes and student results) | [Fixed counts](counts/fixed/counts.csv), [split sizes](splits/protocol.csv) | `presence/` and `pixels/` describe held-out labels. `held_out/` reports class IoU and mIoU. `table3/` gives the equal-site Macro. For the seed-42 gain over A0, use `delta/held_out/<method>-A0/42` for each comparator. |
| Tables 4, 7 and 15 | [Component controls](counts/controls/counts.csv), [selected models and MEKD](counts/selected/counts.csv) | `delta/` gives paired changes. S1 and S2 follow the manuscript site order. For Table 15, also use the fixed counts for A0 and A5. |
| Tables 7–8 | [Checkpoint records](selection/runs.csv) | The epoch and development mIoU identify the selected checkpoint. The fixed-series development values have the precision reported in Table 8. |
| Table 9 | [Candidate utilities](diagnostics/utilities.csv), [summary](diagnostics/proxy.csv) | `proxy/` gives correlations, ranking and sign agreement and the mean absolute routing distance across 16 paired batches. The timing columns are recorded measurements. |
| Tables 10–11 | [Development counts](counts/uncertainty/counts.csv), [bootstrap differences](counts/uncertainty/sorted_differences.csv) | `rgb/` separates the clean reference, two training-matched views and ten RGB conditions. The mean and worst scores use those ten conditions. |
| Table 12 | [LoveDA counts](counts/loveda/counts.csv) | `official_validation/` covers six runs. The 504 internal development images were used for selection. |
| Table 14 and training profiles | [Inference](diagnostics/inference.csv), [training](diagnostics/training.csv) | `inference/` covers student-only forward passes. `training/` summarises the short training profiles. |
| Table 16 | [Fold totals](counts/rotation/counts.csv), [split sizes](splits/protocol.csv), [settings](selection/rotation.yaml) | `rotation/` reports each held-out fold, the equal-site mean and the pooled score. |
| Table 17 and routing | [Screen](selection/screen.csv), [routing](selection/routing.csv) | `lambda/` selects the best eligible seed-42 score within each method. `routing/` summarises run-level mean weights. |

For Table 4, read `held_out/A0/miou/mean`, `held_out/A5/miou/mean` and `delta/held_out/A5-A0/mean`. Replace `mean` with `sd` for the sample standard deviation. For Table 16, F1 through F5 follow the held-out sites in row order. Both methods use seed 42. COSTA-KD uses fold-specific teachers and a coefficient of 0.25. The ten fold totals support all table scores and differences. They do not support per-image resampling or checks of individual patch pairing within a fold. The metric `rotation/delta/macro` gives each fold equal weight, whereas `rotation/delta/pooled` uses summed pixel counts.

The package supports the recorded student comparisons. It does not reconstruct acquisition metadata, all rows of Tables 5–6, teacher scores in Table 13, qualitative maps or original timings from fresh training. Timing summaries use recorded measurements. The package includes the [fixed UAV workflow](TRAINING.md) and [additional training and evaluation workflows](EXPERIMENTS.md) for matched MEKD, five-site rotation and LoveDA. Training requires separately supplied inputs. Historical model weights are excluded. See [Data access](DATA_ACCESS.md) and the [count specification](schemas/COUNTS.md).

## Comparison protocols

The student is GN-DeepLabV3+. The local teacher uses DeepLabV3+ with a ResNet50 encoder and an auxiliary boundary head. The global teacher is SegFormer-B1. Both teachers are frozen during student training. The method weights the local, global and joint predictions using gradient alignment and its stability across the original view and one sampled perturbation. Only the student is used at inference.

- **Fixed series.** A0 uses supervision alone. A3 uses single-environment routing. A5 uses the full model at a distillation coefficient of 0.25. AE and SCKD denote the fixed-coefficient AE-KD and strict SCKD baselines. Their per-image counts come from repeated inference with the original model weights for each seed. See [count provenance](schemas/COUNTS.md#fixed-coefficient-baselines).
- **Component controls.** A5b sets the stability penalty to zero. A5c removes the joint candidate. Both use A5 at 0.25 as their reference. The mean-only run for seed 42 uses the original epoch-48 checkpoint. Equal3 assigns one third to each candidate. Compare A5b with Equal3 to examine adaptive mean-utility weighting.
- **Selection and augmentation.** The suffix `_sel` identifies the separate development-based screen. The selected coefficients are 0.50 for COSTA-KD, 0.90 for AE-KD and 0.50 for strict SCKD. TwoView applies supervision to the clean and perturbed views. Compare it with COSTA_sel for the appearance-matched comparison. Use the fixed series for component attribution.
- **MEKD.** MEKD denotes the matched GN-DeepLabV3+ adaptation with 20 warm-up epochs and 60 distillation epochs. The experiment used OuYangFengOyf/MEKD at revision `3afbefaa7fa5`. The matched adapter, configuration summary and evaluation counts are included. The upstream implementation is distributed separately by its authors.
- **Geographic scope.** Student seeds describe training variability. The held-out sites are shared across seeds. The five rotations have overlapping training sets. The source-group bootstrap is a sensitivity analysis.

## Training and evaluation with authorised inputs

See [Training and evaluation](TRAINING.md) for the optional model dependencies, configuration files, mask encoding and command sequence. Full UAV training inputs, mosaics, private manifests and checkpoints are excluded. The public examples illustrate the [mask format](samples/README.md). Readers can use all numerical checks above without those inputs.

## Licence and citation

The original COSTA-KD software and its accompanying software documentation are covered by the [MIT licence](LICENSE). The experimental statistics and released UAV image–mask pairs are licensed under [CC BY 4.0](DATA_TERMS.md). Third-party software remains subject to its own licences.

Please cite the [accompanying manuscript](CITATION.cff) by Zichan Tan, Yin Tan, Peijing Lin and Qinqin Song. Zichan Tan and Yin Tan share first authorship. Peijing Lin is the corresponding author.
