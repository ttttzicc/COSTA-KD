# Training and evaluation

The [public sample guide](samples/README.md) describes the UAV mask format. Full training requires separate [authorised inputs](DATA_ACCESS.md). The sample identifiers do not encode split membership.

## Software

Use a separate environment for model training. The coefficient screen used PyTorch 2.5.1, CUDA 12.1 and segmentation-models-pytorch 0.5.0. The [training dependency list](requirements-training.txt) pins the direct dependencies for the synthetic CPU checks. The archived experiments do not document every package version. The student inference profile used PyTorch 2.12.1 and CUDA 13.2. These environment descriptions apply to their respective experiments.

### Check the software before using private data

Use Python 3.9 in a clean environment outside the repository. For CPU testing, run these commands from the root. For GPU training, install a compatible PyTorch and torchvision build for your CUDA environment and retain the versions in the requirements file.

```sh
python -m pip install -r requirements-training.txt
python -m pip check
python -B tools/check_local_teacher.py
python -B tools/check_pipeline.py
python -B tools/check_pipeline.py --all
```

The short pipeline check exercises both teachers and A5. The optional `--all` check includes all twelve student templates. It creates four synthetic RGB inputs, checks label decoding and verifies that an invalid sample stops the loader. Each configuration trains for one CPU batch at 64 × 64, validates, saves a checkpoint and evaluates the reloaded model against the validation score. The tests use temporary directories. Allow several GB of free space. There is no need for private images, checkpoints or pretrained downloads.

These checks use a locally constructed SegFormer configuration, random initialisation and the same synthetic teachers across student templates. They disable calibration, augmentation of the validation inputs, mixed precision and learning-rate warm-up. They establish basic execution and checkpoint compatibility. They cannot verify historical training runs or reproduce the paper's accuracy.

For real training, provision the pretrained ResNet50 weights and the SegFormer-B1 model and configuration in their local caches first. A library may fetch missing public inputs. SegFormer training stops if requested pretrained weights cannot be loaded. Loading a complete teacher checkpoint requires the matching architecture and the cached SegFormer configuration. The student evaluation command skips pretrained initialisation. The numerical analysis needs only NumPy.

## Inputs

Work in a private copy of the package. Use only authorised images, masks and trusted checkpoints. Create the local directories if they are absent. Use a separate, empty output directory for each new experiment.

- Put RGB images under `images/` and corresponding single-channel annotation rasters under `annotations/`.
- Prepare UTF-8 files `manifests/train.txt`, `manifests/development.txt` and `manifests/test.txt`. Each nonempty line contains the relative image path and its mask path separated by whitespace. Both entries are relative to the repository root. The entries themselves must contain no spaces. An example line is `images/tile_a.png annotations/tile_a.tif`. Keep the sites disjoint and assign site roles before extracting patches.
- The UAV label map is in [configs/labels.yaml](configs/labels.yaml). Direct codes 1 through 4 map to training classes 0 through 3. Raw codes 0 and 15 are ignored. The loss uses ignore index 255. Patches measure 1024 × 1024 pixels. Keep the training resize square so that random 90-degree rotations preserve batch dimensions.
- Use integer class indices, for example an 8-bit grayscale PNG or a 16-bit single-channel TIFF. A mask containing code 15 keeps all other direct codes unchanged. Do not use colour renderings as labels or encode ignored pixels as 255 in a direct mask. The loader also handles byte-expanded sub-byte TIFFs when the TIFF depth and levels agree. Verify any alternative encoding before use. Unknown codes, colour masks and unreadable samples stop the run. This preserves the specified sample order.
- Weights, private calibration inputs and local run products belong under `weights/`. The fixed-series teacher files are `weights/local/best_miou.pth` and `weights/global_teacher/best_miou.pth`. Use the corresponding separately prepared teacher inputs under `weights/screen/` for the selected series. The optional provider calibration file is `weights/temperatures.json` or `weights/screen/temperatures.json`. Missing calibration metadata defaults to unit provider temperatures. The supplied COSTA-KD, AE-KD and strict SCKD objectives use raw teacher logits and the distillation temperature in their loss configuration.

## Local teacher

The [local teacher](configs/local.yaml) uses a ResNet50 encoder and the DeepLabV3+ decoder in segmentation-models-pytorch 0.5.0. The four-class segmentation head and a one-channel 1 × 1 boundary head share the same 256-channel decoder output. The boundary logits are upsampled to the input resolution by bilinear interpolation.

During teacher training, the objective is cross-entropy plus 0.1 times the binary cross-entropy on boundary logits. A 3 × 3 morphological gradient of the reference mask supplies boundary targets. The loss excludes ignored pixels. During distillation, the frozen teacher supplies only the segmentation logits (`out`) to the student. The boundary output (`aux_boundary`) is used for auxiliary supervision during teacher training.

The local teacher check exercises both heads, backpropagation, rejection of missing auxiliary logits and strict loading of an in-memory state dictionary into a second model. For training with real inputs, use checkpoints from the same architecture and configuration.

## Fixed UAV split

Run the following commands from the root with dependencies installed. Each configuration defaults to seed 42. The teacher training budget is 80 epochs. The global SegFormer-B1 starts from pretrained weights and uses cross-entropy. Teacher checkpoints are selected by development mIoU before student training.

```sh
python -B tools/train.py --config configs/local.yaml
python -B tools/train.py --config configs/global_teacher.yaml
python -B tools/train.py --config configs/A0.yaml
python -B tools/train.py --config configs/A5.yaml
python -B tools/eval.py --config configs/A5.yaml --checkpoint weights/A5/best_miou.pth --split manifests/test.txt
```

Omit `--split` to evaluate on the development manifest. Do not use the test manifest to select checkpoints. For a different student seed, append `--seed 427` or `--seed 3407` to the training command. For example, `--seed 427` with A5 produces `weights/A5_seed427/best_miou.pth`. Use the same configuration with that checkpoint for evaluation. Existing output directories are protected. Choose a fresh run name or output root for repeats. The student uses a batch size of two and accumulates gradients across four steps. Use the default single forward pass for the reported test protocol.

The evaluation script prints a fraction (for example, 0.6250 means 62.50%). The numerical analysis prints percentages. Compare pooled scores after summing pixel counts. Keep full precision for paired differences and use the mean and sample SD across seeds. Check the selected epoch and score in [selection/runs.csv](selection/runs.csv) when interpreting the archived runs.

| Configuration stem | Role |
|---|---|
| A0, A3, A5, AE, SCKD | Fixed supervised, single-environment, full and adaptive-baseline students |
| A5b, A5c, Equal3, TwoView | Mean-only, no-joint, fixed three-candidate and appearance-matched controls |
| COSTA_sel, AE_sel, SCKD_sel | Development-selected coefficient templates |

The implementation in `src/engine/costa_kd.py` contains the candidate distributions, proxy-gradient selection, stable utility and distillation loss. `src/engine/controls.py` contains the two-view supervision and perturbation controls. Configurations under `configs/` use portable paths. The commands above cover the fixed UAV workflow. See [Additional experiments](EXPERIMENTS.md) for the matched MEKD adapter, five-site rotation and LoveDA. Their training entry point combines the recorded settings with private manifests. Numerical checks remain independent of the training dependencies.

Keep private manifests, generated logs, model files and run directories out of shared copies. To verify the distributed numbers, use the recorded counts in this package regardless of which training inputs are available locally.
