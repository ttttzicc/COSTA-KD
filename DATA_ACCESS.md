# Data access

## Public materials

The [experimental statistics](README.md#find-a-result) and verification code are included. Readers can run all numerical checks without access to UAV photographs, masks or model weights. The [public sample](samples/README.md) contains 20 de-identified RGB images and 20 matching semantic segmentation masks. The PNGs contain only pixel data and required format information. These examples illustrate the class encoding and cannot reproduce full training or the study splits.

No application is needed for the materials made public here. See the [CC BY 4.0 data terms](DATA_TERMS.md) and the [MIT software licence](LICENSE).

## Requesting additional UAV data

The remaining UAV imagery and associated annotations are restricted under the Institute's data management rules. Some photographs show sensitive buildings. Researchers may request access by emailing the Institute directly.

**Institute of Next-Generation Marine Information Technology and Computer Vision, Beihai Campus, Guilin University of Electronic Technology**  
桂林电子科技大学北海校区新一代海洋信息技术与计算机视觉研究所

**Institutional email** [hyyjs_guet@126.com](mailto:hyyjs_guet@126.com)

A suggested subject is `COSTA-KD UAV data request`. To help the Institute assess the request, describe your affiliation and contact details, research purpose, the images or labels needed, and planned storage and use. The Institute reviews requests and determines which materials, if any, may be provided and under what conditions. Access is limited to the approved scope. The complete dataset is not guaranteed. The public data licence does not automatically apply to material provided on request.

其余无人机影像及对应标签受研究所数据管理规定限制，研究人员可向上述研究所官方邮箱提交申请。建议说明申请人及所在单位、联系方式、研究目的、所需数据范围和使用与保存方式。研究所审批后仅在获准范围内提供数据，不承诺提供完整数据集。使用已公开的数据无需申请。

## Interpreting the records

The numerical records omit source filenames, site names, coordinates, acquisition metadata, private paths and lookup tables. Class totals can still allow linkage to a known mask. The fixed test uses site codes in manuscript order and nine source groups for resampling. The fixed, control and selected series share pairing codes. Changing them independently would invalidate paired comparisons.

Site rotation is reported as ten summed confusion matrices, one for each method and fold. These support equal-site and pooled scores. They do not support per-image resampling. Sample identifiers are independent of the numerical pairing codes.

## Other inputs and local checks

Obtain LoveDA images separately under the provider's terms. Training used 2,018 official training images with 504 held out for development. All 1,669 official validation images were used for reporting. The [additional workflows](EXPERIMENTS.md) describe the separately obtained MEKD dependency.

Keep the root directories `images/`, `annotations/`, `weights/` and `manifests/` empty or absent in a distribution. Use a separate working copy for training. Keep mapping tables, geospatial files, local logs and model outputs outside the distribution. Run `python -B analysis/check_files.py --release` on a clean copy. Review Git history, any archives and visual content separately. Checksums alone cannot establish anonymity.
