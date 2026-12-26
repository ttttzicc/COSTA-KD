# Additional experiments

To recalculate archived results without model training, follow the [numerical checks](README.md). The commands below run new experiments with authorised inputs. They do not change the distributed CSV files. Full image collections, private manifests, pretrained weights, historical checkpoints and third-party MEKD source are excluded. The [20 public examples](samples/README.md) illustrate the UAV input format.

## Before training

Use a private working copy. Run commands from its root with the [model dependencies and pretrained caches](TRAINING.md). Allow ample disk space for checkpoints. The templates target CUDA and 1024 × 1024 inputs. The training entry point can fall back to CPU, so check the device before starting a full run.

Put UTF-8 manifests under `manifests/`. Each ordinary line contains one RGB image path and one single-channel mask path separated by whitespace. Use paths relative to the package root or absolute paths. Entries cannot contain whitespace. Split membership must be disjoint. Keep all local inputs and run products private.

| Protocol | Selected student runs | Selection | Reporting |
|---|---:|---|---|
| Matched MEKD | 3 | Fixed UAV development | Fixed UAV held-out patches, Tables 4 and 15 |
| Site rotation | 10 | One development site per fold | Five held-out sites, Table 16 |
| LoveDA | 6 | Internal development set | Official validation, Table 12 |

`prepare` checks membership and writes private manifests, run configurations and a checksum plan under `weights/<protocol>/main/`. `train` selects the highest development mIoU at the end of an epoch. It skips completed jobs on repeat invocation. `evaluate` uses those student checkpoints and writes one summed confusion matrix per evaluation to `evaluation.json` inside the run folder. It reuses completed evaluations. Scores are percentages and paired changes are percentage points. It does not export per-image counts or per-site class rows for a new fixed-split run. The archived records for Table 15 remain in [selected counts](counts/selected/counts.csv).

For independent repeats, supply the same fresh alphanumeric `--run` label to all three commands. Keep inputs, generated plans and checkpoints unchanged within a run. If interrupted partway through a job, use a fresh run label. The runner does not resume partially written checkpoints. Keep the output tree outside any release.

## Matched MEKD

Obtain a trusted copy of **OuYangFengOyf/MEKD** at commit `3afbefaa7fa5f6ceb04796345c4a9d692d24cfa0` separately, under its own terms. In the commands, replace `../MEKD` with the directory containing `config.py`, `priors.py`, `losses.py` and `models/`. The adapter checks the nine required Python files against the recorded revision after normalising CRLF line endings. It imports the dependency locally and does not modify its files. The MIT licence in this package does not grant rights to the upstream project.

Use the fixed UAV `train.txt`, `development.txt` and `test.txt` manifests with 927, 240 and 80 pairs, respectively. Keep the two held-out sites separate from training and selection. The adapter cannot infer site identities from paths.

```sh
python -B tools/experiments.py mekd prepare --upstream ../MEKD
python -B tools/experiments.py mekd train
python -B tools/experiments.py mekd evaluate
```

The [matched adaptation](src/engine/matched_mekd.py) uses the [recorded settings](selection/MEKD.yaml) and the same GN-DeepLabV3+ student as A0. It estimates class frequencies and the 30th percentile of four-connected component areas from training masks only. The experts see the last four encoder levels, with twofold pooling on the deepest expert feature. Supervision uses unweighted cross-entropy plus Dice. Adaptations pass the four scan directions explicitly, remove the flat-region boundary response and use FP32 for sensitive calculations.

For each seed (42, 427 and 3407), the first 20 epochs train the student and experts. Prototype initialisation starts at zero-based epoch 5. At the transition the model freezes the teacher-side encoder and experts. Distillation runs for 60 epochs with the same optimiser and scheduler. Exported checkpoints contain only the deployed student and selection metadata. The external frozen UAV teachers are not used.

## Five-site rotation

Supply `manifests/rotation.tsv` with no header. Each line contains a site code, image path and mask path, in that order, separated by tabs. For example, `F1 images/tile_a.png annotations/tile_a.tif` illustrates the three fields. Supply all 1,247 pairs in the original catalogue order. Assign sites from verified membership before preparing folds. F1 through F5 follow the rows of Table 16. The runner filters this ordered catalogue without sorting the images.

| Held out | Development | Train size | Development size | Held-out size |
|---|---|---:|---:|---:|
| F1 | F2 | 130 | 190 | 927 |
| F2 | F3 | 1,007 | 50 | 190 |
| F3 | F4 | 1,157 | 40 | 50 |
| F4 | F5 | 1,167 | 40 | 40 |
| F5 | F1 | 280 | 927 | 40 |

```sh
python -B tools/experiments.py rotation prepare
python -B tools/experiments.py rotation train
python -B tools/experiments.py rotation evaluate
```

For one fold, append `--fold F1` to the training and evaluation commands. Run evaluation without a fold selector after all five finish to obtain both aggregate results. Each fold trains a local boundary-aware teacher and a global SegFormer-B1 on the remaining three sites, then A0 and COSTA-KD at seed 42. The [student settings](selection/rotation.yaml) use a coefficient of 0.25. The training templates use the retained teacher configurations. Some historical teacher records are incomplete, so the templates cannot establish checkpoint identity.

The equal-site score averages five mIoUs. The pooled score sums the five matrices before scoring. The archived [ten fold totals](counts/rotation/counts.csv) retain the counts needed for both summaries.

## LoveDA with independent model selection

Provide `manifests/loveda_train.txt` (2,522 official training pairs) and `manifests/loveda_val.txt` (1,669 official validation pairs). Preserve original image basenames and a single `Rural` or `Urban` directory component for each training image. Use [seven-class masks](configs/labels_loveda.yaml) with raw 0 ignored and raw 1–7 mapped to 0–6.

```sh
python -B tools/experiments.py loveda prepare
python -B tools/experiments.py loveda train
python -B tools/experiments.py loveda evaluate
```

Within each domain, sort by the SHA-256 digest of the UTF-8 string `20261109:<lowercase domain>:<image basename>`. The first rounded 20% in each stratum supply 504 internal development images. The other 2,018 train both teachers and students. Only the reporting step evaluates official validation. The official test split is unused.

The [local](configs/loveda_local.yaml) and [global](configs/loveda_global.yaml) teachers train for 40 epochs at seed 42 with CE plus 0.5 Dice. Use the SegFormer-B2 cache for this protocol. A0 and COSTA-KD each train for 80 epochs at seeds 42, 427 and 3407. Both use the same internal selection split. The [student settings](selection/loveda.yaml) retain the fixed coefficient of 0.25. Evaluation reports the mean and sample SD of within-seed differences.

## Offline checks

```sh
python -B tools/check_experiments.py
python -B tools/check_experiments.py --models
python -B tools/check_experiments.py --upstream ../MEKD
```

The first check uses synthetic memberships and PyYAML. The model checks use temporary 64 × 64 synthetic inputs, CPU execution, random initialisation and no downloads. The second exercises the two teacher and two student roles in both geographic protocols. The third requires the separate MEKD dependency and compresses training into two warm-up epochs and one distillation epoch. These checks verify execution and checkpoint reloads. They do not establish real-world accuracy or reproduce the original hardware environment.
