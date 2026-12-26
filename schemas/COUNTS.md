# Numerical record specification

Except for site rotation, each `counts.csv` row holds one confusion matrix for a single evaluated image. Each per-image row is uniquely identified by the series directory and the tuple (split, method, seed, condition, pair). An image can occur in multiple method and seed rows. The number of records is larger than the number of distinct images.

| Field | Meaning |
|---|---|
| method, seed | Student configuration and training seed |
| split | held_out, development, or official_validation for per-image records. F1 through F5 apply only to fold totals |
| condition | base for the main evaluations, or a named development perturbation |
| pair | Arbitrary index in the shuffled order of this split. Join on split and pair across methods. IDs are local to a split. |
| site, group | S1 and S2 are the two fixed test sites in table order. G1 through G9 denote source groups nested in those sites. Empty fields are unused. |
| c00 … c33 or c66 | Integer pixel counts. The first index denotes the reference class, the second the prediction. |

The UAV class order is mangrove, water, mudflat, built-up/road. LoveDA uses background, building, road, water, barren, forest and agricultural land. Ignored pixels contribute no counts. A completely ignored patch has a zero matrix and remains in the manifest totals. Within a paired comparison, each reference-class row sum must agree for the same image.

| Directory | Records | Design |
|---|---:|---|
| fixed | 1,200 | 5 methods × 3 seeds × 80 patches |
| controls | 960 | 4 controls × 3 seeds × 80 patches |
| selected | 960 | 4 methods × 3 seeds × 80 patches |
| rotation | 10 | 2 methods × 5 fold totals, covering 1,247 patches per method |
| loveda | 10,014 | 2 methods × 3 seeds × 1,669 images |
| uncertainty | 9,360 | 3 methods × 13 conditions × 240 development patches |

### Fixed-coefficient baselines

The 480 per-image matrices for AE-KD and strict SCKD in `counts/fixed/counts.csv` come from repeated inference on the same 80 held-out UAV patches with the original weights for each method and seed (42, 427 and 3407). The method codes are `AE` and `SCKD`. No models were retrained to obtain these counts. The weights and full test inputs are excluded from the distribution.

These records are separate from the coefficient-selection experiments in `counts/selected/`. The held-out UAV bootstrap uses A0, A3 and A5 at seed 42.

### Site rotation

Each row of [rotation counts](../counts/rotation/counts.csv) is one summed 4 × 4 matrix identified by `method`, `seed` and `split`. The `images` column records 927, 190, 50, 40 or 40 patches for F1 through F5, respectively. F1 through F5 follow the row order of Table 16. The two methods use the same reference-class totals within each fold. There are no per-image identifiers or source groups in this table. All entries are integer pixel sums. Do not multiply them by the image count.

For each method, average the five fold mIoUs for the equal-site result. To obtain the pooled result, sum the five matrices before scoring. Subtract A0 from COSTA in each case. This preserves Table 16 and excludes image-level comparisons across protocols. Individual rotation images cannot be resampled from these totals.

## Aggregation

Sum matrices over the relevant patches before scoring. For each class, divide the diagonal count by the row sum plus column sum minus that diagonal count. When the union is zero, the implementation assigns zero. Average the class IoUs and multiply by 100 to obtain mIoU in percent. A site's weight in the macro score is independent of its number of valid pixels.

For A0, A3, AE, SCKD and A5 in the fixed UAV test, use the same calculations for every method and seed.

- **Table 2.** Sum all 80 matrices at seed 42 to compute class IoU and pooled mIoU. Subtract the unrounded A0 mIoU for the same seed to obtain each gain in percentage points.
- **Table 3.** Sum 40 matrices per site and compute each site's mIoU. Average the two unrounded site scores with equal weights. Both `held_out/<method>/macro` and `table3/<method>/macro` report this value.
- **Table 4, panel A.** Sum all 80 matrices per seed before computing pooled mIoU. For each comparison, subtract the two pooled scores within each seed. For example, `delta/held_out/AE-A0` gives AE-KD minus supervised training.

Compute means and sample standard deviations (`ddof=1`) across the three seeds from the unrounded scores or within-seed differences. Only the reported values are rounded to two decimal places. Run `python -B analysis/verify.py --fixed-summary` to display them. The verifier calculates from integer counts and uses `expected/metrics.csv` only to check its results.

## Intervals

Each column of `uncertainty/sorted_differences.csv` contains 10,000 independently sorted values of one paired difference, in percentage points, for seed 42. A5 is the target and the name after the first underscore identifies the comparator. Columns have no joint row correspondence. Taking the 2.5th and 97.5th percentiles gives the archived confidence limits. The original image sequence and individual draw indices are omitted.

The optional bootstrap recomputes the distributions from de-identified matrices. Patch resampling draws 40 images with replacement in each site. Group resampling draws the original number of groups within each site and includes all images in each selected group. Both use seed 20260814. For development perturbations, seed 20260731 draws 240 images with replacement, shared across models and conditions. The clean-relative drop equals clean mIoU minus mean mIoU across the ten RGB conditions. Shuffling the input order changes which images are drawn at a fixed random seed. The new Monte Carlo limits can therefore differ slightly from the archived endpoints.

## Selection records

`selection/runs.csv` contains all 55 selected student evaluations. Development scores are recorded at the available precision. `selection/screen.csv` records 23 seed-42 candidates. Only eligible rows enter the coefficient selection, and a blank epoch means that no epoch was available for that entry. `selection/routing.csv` contains means and extrema of epoch averages for the three selected COSTA-KD runs. It cannot resolve site- or class-specific routing.
