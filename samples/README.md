# UAV image and mask examples

The [images](images/) and [masks](masks/) directories contain 20 matching pairs of 1024 × 1024 PNGs. The anonymous filenames run from `sample_01.png` through `sample_20.png` in randomised order. The examples illustrate the input format and do not represent the full study splits.

## Pairing and use

Open the [first image](images/sample_01.png) as 8-bit RGB and its [matching mask](masks/sample_01.png) as a single-channel 8-bit raster. Use the same basename in both folders. Masks can appear nearly black in image viewers because the stored integers are small. Apply the display colours below for viewing. If resizing a mask, use nearest-neighbour interpolation.

## Class key

| PNG pixel value | Land cover | Training target | Display RGB |
|---|---|---|---|
| 0 | Ignore | 255 | 0, 0, 0 |
| 1 | Mangrove | 0 | 34, 139, 34 |
| 2 | Water | 1 | 30, 144, 255 |
| 3 | Mudflat | 2 | 210, 180, 140 |
| 4 | Built-up / road | 3 | 220, 20, 60 |

Read the raw values from the PNG. For evaluation exclude raw 0 and subtract one from values 1–4. The [UAV loader configuration](../configs/labels.yaml) performs this mapping during training. Supply raw values to the loader to avoid mapping twice. Colours are for visualisation only. Reserve raw 0 for ignored areas, including any redacted regions. The separate LoveDA encoding does not apply here.

## Verification

Run `python -B analysis/check_files.py --release` from the repository root. The check expects exactly 20 pairs and validates their SHA-256 digests, dimensions, channel layout and class range. The distributed PNGs use unfiltered rows and a single compressed image block. Ancillary metadata, extra chunks and trailing bytes are rejected. The conversion retained all RGB values and raw label IDs. No original filenames, georeferencing tags or lookup tables are included.

The public examples and this class key are covered by [CC BY 4.0](../DATA_TERMS.md). See [data access](../DATA_ACCESS.md) for requests for other images.
