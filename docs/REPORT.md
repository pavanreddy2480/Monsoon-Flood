# Cloud-Robust Flood Mapping by Fusing Sentinel-1 Radar and Sentinel-2 Optical Imagery

**Project report (draft), December 2026**
Author: _add name, roll number and course_

## Abstract

Monsoon floods happen under cloud, when optical satellites cannot see the ground. Radar satellites see through cloud, but their images are harder to interpret. We train segmentation models that fuse Sentinel-1 radar and Sentinel-2 optical imagery, and measure how their accuracy changes as cloud cover rises from 0 to 100 %. On the Sen1Floods11 test split, our dual-encoder model with cross-attention reaches a water IoU of 85.9 % in clear sky and 77.9 % when half of the optical image is hidden by opaque synthetic cloud. At that cloud cover, it beats a radar-only model by 10.5 points and an optical-only model by 10.8 points. It does not beat simple feature concatenation: the difference is within the test uncertainty in every condition we compared. An ablation shows that training with synthetic clouds matters far more than the choice of fusion block. We also map flood duration over the 2021 monsoon in part of Bihar, India, and show that the radar-based map is probably an underestimate.

## 1. Introduction

Emergency teams need to know where the water is while a flood is happening. Two free satellite missions can help:

- **Sentinel-2 (optical)** shows water clearly through indices such as NDWI and MNDWI, but it cannot see through cloud.
- **Sentinel-1 (radar)** works through cloud and at night. Calm water appears dark. Speckle, wind-roughened water and radar shadow make the images harder to interpret.

The goal is a model that uses optical information where the sky is clear and falls back on radar where it is not. We ask four questions:

1. Does cross-attention fusion beat radar-only, optical-only and simpler fusion?
2. How does accuracy change with cloud cover?
3. Which training labels give the best model?
4. Can the model produce flood-duration maps for an Indian monsoon season?

## 2. Data

### 2.1 Sen1Floods11

Sen1Floods11 [1] contains 512 × 512 pixel chips at 10 m resolution from flood events around the world, with paired Sentinel-1 and Sentinel-2 images.

| Set | Chips | Labels | Use |
|---|---:|---|---|
| Weakly labelled | 4,160 used of 4,384 | Automatic: radar Otsu threshold and Sentinel-2 index | Training |
| Hand-labelled, train | 252 | Hand | Training and fine-tuning |
| Hand-labelled, validation | 89 | Hand | Model, threshold and label-setting selection |
| Hand-labelled, test | 90 | Hand | Main scores (14 of these chips are from India) |
| Hand-labelled, Bolivia | 15 | Hand | Test on an unseen location |

The 224 weak chips from Bolivia were removed, so that Bolivia stays unseen. No other weak chip overlaps a held-out chip.

### 2.2 Other data

- **Copernicus DEM (30 m)** for relief and slope.
- **Sentinel-2 cloud masks** over India, June to September 2021, for realistic cloud shapes. Training and test clouds come from different image tiles.
- **For Bihar:** Sentinel-1 GRD, Sentinel-2 L1C and the JRC Global Surface Water occurrence layer [2].

## 3. Method

### 3.1 Input features

| Branch | Channels |
|---|---|
| Radar (9) | VV, VH, VV−VH, 7 × 7 means of VV and VH, 7 × 7 standard deviation of VV, relief, slope, validity mask |
| Optical (11) | Blue, green, red, near-infrared, two short-wave infrared bands, NDWI, MNDWI, NDVI, AWEI, clear mask |

### 3.2 Synthetic clouds

The hand labels exist only where the optical image was clear, so the effect of real cloud cannot be scored on them. We keep the labels and cover the optical input instead. Real cloud shapes are grown or shrunk until they cover exactly 25, 50 or 75 % of a chip; at 100 % the whole chip is covered. There are two modes:

- **Removed:** covered pixels are deleted, and the model is told where they were.
- **Realistic:** covered pixels are replaced by opaque bright cloud, with haze at the edges and shadows. The model is not told.

Water indices are computed after the clouds are added, so the clouds affect them too.

**Leak check.** In our first full run the realistic clouds let 3 % of the ground signal through. The optical-only model learned to read it and scored 69 % under full cloud. Those scores were discarded, the clouds were made opaque and all models were retrained. The notebook now stops if two different scenes under the same cloud do not look identical. All results in this report are from the corrected run.

### 3.3 Models

All models are U-Nets with ImageNet-pretrained ResNet-34 encoders.

| Model | Structure | Parameters in training |
|---|---|---:|
| SAR only | One encoder, radar features | 24.5 M |
| Optical only | One encoder, optical features | 24.5 M |
| Early fusion | One encoder, all features stacked | 24.5 M |
| Concatenation | Two encoders, features concatenated at every scale | 46.6 M |
| Cross-attention (ours) | Two encoders, cross-attention in both directions at 1/8 and 1/16 scale, reliability gate | 48.2 M |

The **reliability gate** predicts where the ground is visible in the optical image. It is trained directly, because the true cover of the synthetic clouds is known. Its output scales the optical features at every level and lowers the attention given to cloudy areas. Both two-encoder models also have a **radar head** during training, which makes the radar encoder map water by itself.

### 3.4 Training and evaluation

- **Loss:** binary cross-entropy plus Dice on valid pixels, plus the gate and radar-head losses where they apply.
- **Augmentation:** flips, rotations, radar noise, brightness changes, synthetic clouds, and full removal of the optical input for 30 % of samples (not for the optical-only model).
- **Label settings:** `otsu` (radar threshold), `s2` (optical index), `agree` (only pixels where both agree), `hand`, and `ft` (`s2`, then fine-tuning on `hand`).
- **Runs:** 56 training runs on two NVIDIA T4 GPUs, about 8 hours of parallel training. `hand`, `s2` and `ft` have three seeds; the other label settings and the ablations have one.
- **Metric:** water IoU pooled over all pixels of a split. Checkpoints and decision thresholds are chosen on validation chips.
- **Uncertainty:** standard deviation over seeds, and 95 % intervals from a paired bootstrap over test chips (2,000 resamples).

`ft` was chosen as the main setting because the fusion models had the highest mean validation IoU with it (77.5, against 76.8 for `hand` and 75.3 for `s2`).

## 4. Results

### 4.1 Main comparison

Test water IoU (%), `ft` labels, mean ± standard deviation over three seeds:

| Model | Clear | 50 % removed | 100 % removed | 50 % realistic | 100 % realistic | Bolivia, clear |
|---|---:|---:|---:|---:|---:|---:|
| SAR only | 67.3 ± 1.0 | 67.3 ± 1.0 | 67.3 ± 1.0 | 67.3 ± 1.0 | 67.3 ± 1.0 | 51.9 ± 8.0 |
| Optical only | 85.5 ± 0.5 | 68.9 ± 0.3 | 10.2 ± 1.4 | 67.0 ± 0.6 | 4.9 ± 6.0 | **83.0 ± 0.1** |
| Early fusion | 84.8 ± 0.1 | 77.1 ± 0.9 | 66.3 ± 1.0 | 77.1 ± 0.6 | 67.1 ± 0.6 | 81.7 ± 0.5 |
| Concatenation | **86.2 ± 0.2** | 77.7 ± 0.1 | 68.1 ± 1.0 | 76.7 ± 0.3 | 67.9 ± 1.1 | 81.7 ± 1.2 |
| Cross-attention (ours) | 85.9 ± 0.7 | **78.3 ± 0.8** | **68.2 ± 0.7** | **77.9 ± 0.6** | **68.2 ± 0.5** | 82.3 ± 0.5 |

Bold marks the highest value in a column, not a significant difference. In clear sky, two rules without training score 54.6 (Otsu threshold on radar) and 64.5 (water index on optical). Averaging the predictions of our three seeds gives 86.8 in clear sky and 78.9 at 50 % realistic cloud.

Cross-attention minus each other model, in IoU points with 95 % intervals:

| Compared with | Clear | 50 % realistic | 100 % realistic |
|---|---:|---:|---:|
| SAR only | **+18.6** [11.3, 28.4] | **+10.5** [5.7, 17.5] | +0.9 [−0.5, 2.8] |
| Optical only | +0.4 [−1.5, 1.7] | **+10.8** [5.8, 16.1] | **+63.3** [51.8, 72.0] |
| Early fusion | +1.1 [−0.04, 3.0] | +0.7 [−0.5, 2.7] | +1.1 [−0.6, 3.3] |
| Concatenation | −0.3 [−2.3, 0.8] | +1.2 [−1.4, 3.6] | +0.3 [−1.8, 2.1] |

Bold differences have an interval that excludes zero.

### 4.2 Effect of cloud cover

![Water IoU against cloud cover](../run2_results/fig_cloud_curves_ft.png)

The optical-only model falls to the radar level at about 50 % cloud and fails under full cloud. The fusion models decline gradually and end at the radar level. For the fusion models, the result is almost the same whether or not they are told where the clouds are.

![Example predictions under 50 % realistic cloud](../run2_results/fig_examples.png)

_Blue: correct water. Red: missed water. Orange: false water. Grey: no label._

### 4.3 Effect of the training labels

Clear-sky water IoU (%), first seed:

| Model | `otsu` | `agree` | `s2` | `hand` | `ft` |
|---|---:|---:|---:|---:|---:|
| SAR only | 59.6 | 64.2 | 68.8 | 69.1 | 66.7 |
| Optical only | 63.4 | 84.7 | 84.1 | 83.1 | 85.0 |
| Cross-attention | 57.8 | 70.9 | 83.5 | 85.8 | 86.7 |

- `otsu` is the weakest setting for all three models, including the radar-only model.
- `agree` works for the optical-only model but not for the two models that use radar. A likely reason is that it ignores the pixels where the radar threshold is wrong, so these models never learn from them.
- Over three seeds, cross-attention scores 85.7 with the 252 hand-labelled chips alone and 85.9 with `ft`. Weak pre-training therefore adds little in clear sky.

### 4.4 Ablations

Cross-attention model, `hand` labels, one seed, water IoU (%):

| Version | Clear | 50 % realistic | 100 % realistic |
|---|---:|---:|---:|
| Full model | 85.8 | 77.3 | 68.9 |
| Without cloud augmentation and optical dropout | 86.7 | 43.5 | 37.0 |
| Without terrain | 85.3 | 75.0 | 66.2 |
| Raw bands only | 84.9 | 75.9 | 68.7 |
| Without radar head | 86.0 | 78.1 | 67.7 |
| Without reliability gate | 86.3 | 78.0 | 69.9 |

Cloud augmentation has by far the largest effect. Terrain and the engineered features may help a little under cloud. The gate finds cloud almost perfectly (mean trust 0.00 under realistic cloud and 0.96 in clear areas), but removing it does not lower accuracy. Differences of one or two points may be chance, because there is only one seed.

### 4.5 Flood and permanent water

In clear sky the ensemble of three seeds finds 99.4 % of permanent water and 89.7 % of other water, which includes flood water. At 50 % realistic cloud it finds 99.5 % and 81.8 %.

### 4.6 Published results

Reported clear-sky water IoU on the same test split ranges from 80.7 (U-Net) to 84.0 (U-Net Base) among the models we list, including Prithvi-EO-2.0 (82.2 to 82.5) and Prithvi-CAFE (83.4). These values are taken from Table 1 of the Prithvi-CAFE paper [3]. Our 85.9 is in the same range or slightly higher. Input bands, training labels and the way IoU is averaged can differ, so this is not a controlled comparison. _To do before submission: check each number against its original paper._

## 5. Case study: Bihar, monsoon 2021

We mapped a 15 × 15 km area of the Kosi and Darbhanga plains on 13 Sentinel-1 dates from June to October 2021. **Hydroperiod** is the share of these dates on which a pixel is mapped as water. It uses only radar input, so that dates with and without a clear optical image are comparable.

![Hydroperiod and seasonal flooding in Bihar](../run2_results/fig_hydroperiod.png)

The mapped water area rises from 23 km² on 3 June to a peak of 169 km² on 21 July (about 72 % of the area), falls to 57 km² on 1 October, and rises again to 112 km² on 25 October. We have not checked the cause of the second rise.

![Mapped water area over the season](../run2_results/fig_water_area.png)

There are no hand labels here, so we compared three maps on the clear pixels of the seven dates that had a usable optical image within three days:

| Map | Total water area on clear pixels | Relative to the water index |
|---|---:|---:|
| Water index (MNDWI > 0) | 701 km² | 100 % |
| Our model, radar and optical | 546 km² | 78 % |
| Our model, radar only | 397 km² | 57 % |

A simple index can mark wet ground as water: on the labelled test chips, a similar rule (NDWI or MNDWI above 0) has a precision of only 67 %. The true gap is therefore probably smaller. Even so, the hydroperiod map is best read as a low estimate.

## 6. Discussion

1. **Fusion is worth using, but attention is not clearly better.** Fusion matches the best single sensor in clear sky and under full cloud, and beats both in between. Cross-attention, concatenation and early fusion are very close.
2. **Training matters more than architecture.** Without practice on clouds, the fusion model falls below radar-only at 50 % realistic cloud (43.5 against 69.6 for radar-only with `hand` labels).
3. **Labels from the optical index are the best weak labels for the models that use radar.** Labels made from radar carry the errors of the radar threshold.
4. **The idea transfers to India.** The model scores 91.3 on the 14 Indian test chips, and the Bihar maps show a plausible season. They still need checking against independent flood maps.

## 7. Limitations

- Synthetic clouds are not real clouds. Thin cirrus, haze and cloud-detector errors are only partly covered.
- The hand labels were drawn where the optical image was clear, which favours optical input in clear-sky scores.
- The test split has 90 chips and Bolivia has 15.
- The `otsu` and `agree` settings and the ablations have one seed.
- The Copernicus DEM was edited over known water bodies, so terrain carries some information about permanent water.
- Radar and optical images can miss water under dense vegetation, and flooded rice fields look like flood water.
- The Bihar maps were not compared with Copernicus EMS flood outlines, as the proposal had planned.

## 8. Conclusion

Fusing radar and optical imagery gives flood maps that are as good as optical maps in clear sky and degrade gradually to radar quality under full cloud. At 50 % cloud, fusion is 10 to 11 IoU points better than either sensor alone. Cross-attention performs as well as concatenation, not better. The largest gain in robustness came from training with synthetic clouds. The next steps are a comparison with independent flood outlines for Bihar and a test on real cloudy images.

## Reproducibility

The full experiment is in [`monsoon_flood_mapping.ipynb`](../monsoon_flood_mapping.ipynb). All tables and figures are in [`run2_results/`](../run2_results). A plain-language explanation is in [`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md).

## References

1. D. Bonafilia, B. Tellman, T. Anderson, E. Issenberg. Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 2020.
2. J.-F. Pekel, A. Cottam, N. Gorelick, A. S. Belward. High-resolution mapping of global surface water and its long-term changes. Nature, 2016.
3. Prithvi-Complimentary Adaptive Fusion Encoder (CAFE): unlocking full-potential for flood inundation mapping. [arXiv:2601.02315](https://arxiv.org/abs/2601.02315).
