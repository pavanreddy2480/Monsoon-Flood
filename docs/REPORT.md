# Cloud-Robust Flood Mapping by Fusing Sentinel-1 Radar and Sentinel-2 Optical Imagery

**Project report (draft), 27 December 2026**
Author: _add name, roll number and course_

> **Status.** All 179 planned training runs are finished. The numbers in this report are final unless a run is repeated.

## Abstract

Monsoon floods happen under cloud, when optical satellites cannot see the ground. Radar satellites see through cloud, but their images are harder to interpret. We fuse Sentinel-1 radar and Sentinel-2 optical imagery and ask what makes a flood map reliable under cloud and on floods that the model has never seen. Earlier methods are rebuilt and trained on the same images with the same recipe. On 455 images of seven unseen floods, adding training images from more floods, including their real clouds, raises the water IoU under real cloud from 68.1 to 85.6 %. A control experiment shows that most of this gain comes from the additional floods and their radar-based labels, and 3.3 points from learning under real clouds. On an Indian flood that was kept out of training, the model reaches 57.6 % over the whole image under real monsoon clouds, against 48.0 % for a threshold rule of the kind used in operational Indian flood mapping. Only under the clouds the two are level. The fusion design matters much less: cross-attention is not better than simple concatenation, and the earlier SMAGNet is not clearly behind when it gets the same inputs. In clear sky, an optical-only U-Net is as good as fusion.

## 1. Introduction

Emergency teams need to know where the water is while a flood is happening. Two free satellite missions can help:

- **Sentinel-2 (optical)** shows water clearly through indices such as NDWI and MNDWI, but it cannot see through cloud.
- **Sentinel-1 (radar)** works through cloud and at night. Calm water appears dark. Speckle, wind-roughened water and radar shadow make the images harder to interpret.

Fusing the two is not new. SMAGNet [6] already combines them with gates and stays accurate when optical data is missing. Open questions are how much the network design contributes when everything else is equal, whether synthetic clouds prepare a model for real ones, and how such models compare with the threshold rules used in studies of Indian floods. We ask:

1. Does cross-attention fusion beat single sensors, simpler fusion and earlier methods under equal conditions?
2. How does accuracy change with cloud cover?
3. Does training under real clouds help on floods that the model has never seen?
4. Does the model work on an Indian flood without any Indian training image, and does it beat threshold rules there?
5. Can it map flood duration over a monsoon season?

**Contributions.** (a) A comparison of our models with four earlier methods on the same images and with the same recipe. (b) A test of training under real clouds, with a control that separates the effect of the clouds from the effect of more data. (c) A test on an Indian flood kept out of training, against the rules of three Indian studies.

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

### 2.2 C2S-MS Floods: real clouds

C2S-MS Floods [7] contains 900 radar and optical pairs from 18 flood events. Its optical images contain **real clouds, which are labelled**, and its water labels were drawn on the radar image. Water is therefore known under the clouds too.

Most of its events are also in Sen1Floods11. Seven events (455 chips) are not, and they serve as unseen floods. Its 68 Indian chips show the same flood as the Indian chips of Sen1Floods11: Assam, 12 August 2016.

### 2.3 Other data

- **Copernicus DEM (30 m)** for relief and slope, and height above nearest drainage for one of the Indian rules.
- **Sentinel-2 cloud masks** over India, June to September 2021, for the shapes of the synthetic clouds. Training and test clouds come from different image tiles.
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

**Leak check.** In our first full run the realistic clouds let 3 % of the ground signal through. The optical-only model learned to read it and scored 69 % under full cloud. Those scores were discarded, the clouds were made opaque and all models were retrained. The notebook now stops if two different scenes under the same cloud do not look identical. No result in this report comes from the uncorrected run.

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

### 3.4 Earlier methods, rebuilt

| Method | Input | Notes |
|---|---|---|
| SMAGNet [6] | VV, VH; blue, green, red, near-infrared | The closest earlier method: gated radar and optical fusion |
| SMAGNet with our inputs | All our channels, ImageNet weights in both encoders | Separates the design from the inputs |
| SegFormer-B2 | Six optical bands | Pre-trained transformer |
| Prithvi-EO-2.0 300M | Six optical bands | Geospatial foundation model with a light decoder |
| FCN-ResNet50 | Radar | Radar-only reference |

They use the same 252 hand-labelled chips, training steps, synthetic clouds, model selection and scoring as our models. This tests the designs. It is not the authors' own training.

### 3.5 Training under real clouds

Half of every batch comes from Sen1Floods11 hand-labelled chips, and half from C2S-MS chips with real clouds. There are two experiments:

| Experiment | C2S-MS training chips | Test |
|---|---|---|
| **Unseen floods** | 249, from floods that Sen1Floods11 also contains | 455 chips of the 7 other floods |
| **India** | 577, from all floods except India; the Indian chips of Sen1Floods11 are left out too | 68 Indian chips |

**Control.** The same chips are used, but the area under real cloud is left out of the training. Only a gain over this control can be credited to the clouds. No test flood is used for training, checkpoint selection or thresholds. The notebook stops if a test chip overlaps a chip used for training or validation.

### 3.6 Indian threshold rules

| Rule | Based on | Applied as |
|---|---|---|
| Otsu on VV | Patna 2023, IIT Roorkee [9] | One radar threshold for the scene |
| Tile Otsu + HAND | Flood maps of NRSC/ISRO [8] | Threshold per tile, and only terrain below 15 m above the nearest drainage |
| Otsu on VV and VH + change | Kosi, Bihar [10] | Simplified, because few details are openly readable |

We wrote these rules from the descriptions in the papers. They are not the authors' code or official maps.

### 3.7 Training and evaluation

- **Loss:** binary cross-entropy plus Dice on valid pixels, plus the gate and radar-head losses where they apply.
- **Augmentation:** flips, rotations, radar noise, brightness changes, synthetic clouds, and full removal of the optical input for 30 % of samples (not for optical-only models).
- **Label settings:** `s2` (weak optical-index labels), `hand` (252 hand-labelled chips), and `ft` (`s2`, then fine-tuning on `hand`). `ft` is the main setting for our own models, because the validation chips favoured it. Comparisons with earlier methods use `hand` for all.
- **Metric:** water IoU pooled over all pixels of a split. Checkpoints and thresholds are chosen on validation chips.
- **Uncertainty:** mean ± standard deviation over three seeds. Differences have a 95 % interval from a paired bootstrap over test chips. A second interval resamples whole floods, which is the stricter test for claims about new places. In Sections 4.2 to 4.4, p-values are corrected for the number of comparisons (Holm).

## 4. Results

### 4.1 Fusion against single sensors

Test water IoU (%) on Sen1Floods11, `ft` labels:

| Model | Clear | 50 % removed | 100 % removed | 50 % realistic | 100 % realistic | Bolivia, clear |
|---|---:|---:|---:|---:|---:|---:|
| SAR only | 68.0 ± 1.3 | 68.0 ± 1.3 | 68.0 ± 1.3 | 68.0 ± 1.3 | 68.0 ± 1.3 | 48.3 ± 12.1 |
| Optical only | 83.2 ± 1.1 | 67.0 ± 0.5 | 10.1 ± 0.9 | 65.7 ± 0.5 | 6.2 ± 4.9 | 82.0 ± 0.4 |
| Early fusion | 85.0 ± 0.2 | 77.7 ± 0.5 | 66.7 ± 0.9 | 77.3 ± 0.2 | 67.4 ± 0.5 | 81.9 ± 0.3 |
| Concatenation | **85.9 ± 1.4** | **78.2 ± 1.4** | **68.6 ± 0.9** | **77.5 ± 1.3** | **68.9 ± 0.8** | **82.7 ± 0.3** |
| Cross-attention (ours) | 85.5 ± 0.4 | 77.9 ± 0.8 | 67.8 ± 1.6 | 77.2 ± 0.9 | 67.9 ± 1.7 | 82.1 ± 1.3 |

Bold marks the highest value in a column, not a significant difference.

Cross-attention minus each other model, in IoU points:

| Compared with | Clear | 50 % realistic | 100 % realistic |
|---|---:|---:|---:|
| SAR only | **+17.5** [10.5, 27.0] | **+9.2** [5.0, 15.1] | 0.0 [−1.1, 1.0] |
| Optical only | **+2.3** [0.7, 3.8] | **+11.5** [6.2, 16.9] | **+61.8** [49.9, 70.5] |
| Early fusion | +0.5 [−1.2, 2.4] | −0.1 [−1.8, 2.0] | +0.6 [−1.6, 3.3] |
| Concatenation | −0.4 [−1.4, 0.2] | −0.3 [−1.4, 0.5] | −1.0 [−3.5, 0.7] |

Bold differences have an interval that excludes zero.

- **At half cloud cover, fusion is 9 to 12 points better than either sensor alone.** Under full cloud it ends at the radar level.
- **The three fusion designs are level.** Cross-attention brings no measurable gain over concatenation.
- **The clear-sky gain over optical-only is not a real advantage.** All models here are selected for an average over cloudy and clear images. An optical U-Net trained and selected on clear images only reaches 86.2 ± 0.1 (Section 4.2).

![Water IoU against cloud cover](../run3_results/final/fig_cloud_curves_ft.png)

![Example predictions under 50 % realistic cloud](../run3_results/final/fig_examples.png)

_Blue: correct water. Red: missed water. Orange: false water. Grey: no label._

### 4.2 Comparison with earlier methods

Same 252 hand-labelled chips, same recipe, test water IoU (%):

| Model | Clear | 50 % realistic | 100 % realistic |
|---|---:|---:|---:|
| **Cross-attention (ours)** | 85.6 ± 0.5 | **77.1 ± 0.2** | **69.2 ± 0.2** |
| Concatenation (ours) | 85.3 ± 1.0 | 76.1 ± 1.3 | 67.8 ± 1.2 |
| SMAGNet with our inputs | 83.2 ± 0.2 | 74.7 ± 0.2 | 68.4 ± 0.3 |
| SMAGNet, published inputs | 79.8 ± 0.6 | 71.2 ± 0.1 | 65.4 ± 0.1 |
| SegFormer-B2 | 83.2 ± 0.3 | 64.4 ± 0.4 | 0.0 ± 0.0 |
| Prithvi-EO-2.0 300M | 78.7 ± 1.4 | 67.1 ± 0.3 | 3.7 ± 3.0 |
| FCN-ResNet50, radar | 67.4 ± 1.0 | 67.4 ± 1.0 | 67.4 ± 1.0 |

Ours minus each earlier method:

| Compared with | Clear | 50 % realistic |
|---|---:|---:|
| SMAGNet, published inputs | **+5.8** [2.4, 10.5] | **+5.9** [1.4, 11.6] |
| SMAGNet with our inputs | +2.3 [−0.1, 6.8] | +2.4 [−0.4, 6.8] |
| SegFormer-B2 | +2.4 [−0.2, 6.9] | **+12.8** [6.4, 19.8] |
| Prithvi-EO-2.0 300M | +6.9 [5.0, 9.2] (see below) | **+10.0** [6.1, 14.1] |
| FCN-ResNet50, radar | **+18.1** [11.1, 27.3] | **+9.7** [5.2, 15.7] |

- Under partial cloud, ours is better than all earlier methods with their published inputs.
- **More than half of the gap to SMAGNet comes from the inputs.** With our inputs, the difference is no longer clear.

**Does our scoring agree with published values?** Three models were trained and selected on clear images with six raw bands, as in the optical papers:

| Model | Published | Measured here |
|---|---:|---:|
| U-Net, ResNet-34 | 84.0 [3] | 86.2 ± 0.1 |
| SegFormer-B2 | 83.4 ± 0.3 [5] | 85.2 (1 seed) |
| Prithvi-EO-2.0 300M | 82.2 to 83.1 [4, 5] | 79.9 (1 seed) |

The U-Net and SegFormer score about 2 points higher here, and Prithvi 2 to 3 points lower. Two conclusions follow. Values measured here must not be ranked against published ones. And our version of Prithvi is weaker than the authors' own, so its clear-sky gap is not evidence that our model is better.

The same check answers a second question. **In clear sky, the optical U-Net (86.2) is as good as our fusion model (85.6) or slightly better** (difference 0.6 [0.0, 1.3], p = 0.085). The case for fusion is cloud.

### 4.3 Real clouds on unseen floods

Water IoU (%) on 455 chips of seven unseen floods:

| Model | All pixels | Only under real cloud |
|---|---:|---:|
| Cross-attention, hand labels only | 81.8 ± 1.5 | 68.1 ± 4.8 |
| Cross-attention, more floods, clouds left out (control) | 87.5 ± 1.0 | 82.3 ± 1.4 |
| **Cross-attention, more floods with real clouds** | **88.7 ± 0.5** | **85.6 ± 0.4** |
| Concatenation, more floods with real clouds | 88.7 ± 0.4 | 85.5 ± 0.6 |
| SMAGNet, more floods with real clouds | 87.6 ± 0.6 | 86.2 ± 0.8 |
| Radar only, more floods with real clouds | 85.0 ± 0.7 | 84.4 ± 0.7 |
| Radar only, hand labels only | 80.4 ± 2.9 | 78.0 ± 3.9 |
| Otsu on VV | 39.9 | 59.3 |

Cross-attention with real clouds minus:

| Compared with | All pixels | Only under real cloud | Under real cloud, interval over floods |
|---|---:|---:|---:|
| Hand labels only | **+6.9** [4.4, 9.8] | **+17.5** [11.5, 24.7] | [12.7, 38.7] |
| Control | **+1.2** [0.5, 2.1] | **+3.3** [1.6, 5.4] | [1.0, 13.5] |
| Concatenation, same training | 0.0 [−0.6, 0.6] | +0.1 [−0.4, 0.7] | [−1.0, 3.7] |
| SMAGNet, same training | +1.1 [0.2, 2.1] | −0.6 [−1.5, 0.5] | [−2.3, 6.0] |
| Radar only, same training | **+3.7** [2.2, 5.6] | +1.2 [−0.4, 3.5] | [−1.4, 14.8] |

- **Synthetic clouds were not enough.** A model trained only on Sen1Floods11 with synthetic clouds scores 68.1 under real cloud, below the radar-only model with the same labels (78.0).
- **Training on more floods with their real clouds adds 17.5 points under cloud.** The control accounts for about 14 of them. They come from the additional places and from water labels drawn on radar, which our experiment cannot separate. Learning under the clouds adds 3.3 points.
- **The cloud effect is small over the whole image.** The gain of 1.2 points is no longer clear when whole floods are resampled ([−0.5, 2.1]).
- **The design hardly matters.** Concatenation is equal to cross-attention. SMAGNet is slightly lower over all pixels, but not when whole floods are resampled ([−0.4, 7.8]).
- **Fusion helps in the visible part of the image.** Under the clouds it is not clearly better than radar alone.

Results per flood, only under real cloud. One flood without water under cloud is left out:

| Event | Water under cloud (1,000 pixels) | Control | Real clouds |
|---|---:|---:|---:|
| `749aca10` (Australia) | 3,477 | 86.4 ± 0.6 | 88.0 ± 0.6 |
| `4567c2a2` (Texas, USA) | 572 | 60.7 ± 1.0 | 69.2 ± 3.4 |
| `dc70be79` (Kenya and Uganda) | 374 | 85.8 ± 9.0 | 97.7 ± 0.1 |
| `8fcb3e59` (Congo basin) | 76 | 81.0 ± 2.0 | 64.8 ± 7.1 |
| `e7d1917e` (Austria and Slovakia) | 10 | 12.5 ± 7.0 | 28.5 ± 11.1 |
| `e92c811f` (West Africa) | 1 | 57.1 ± 7.6 | 67.9 ± 2.3 |

Five floods improve and one gets worse. The Australian flood holds most of the water, so it dominates the pooled score. The places are read from the image coordinates.

### 4.4 An Indian flood kept out of training

All models in this section were trained and selected without any Indian chip. The test uses all 68 chips of the Assam flood of 12 August 2016. Water IoU (%):

| Model | Real monsoon clouds, all pixels | Only under real cloud | Clear sky, hand labels |
|---|---:|---:|---:|
| **Cross-attention, trained with real clouds** | **57.6 ± 0.1** | **49.1 ± 0.4** | 70.2 ± 1.6 |
| Cross-attention, control | 56.5 ± 0.7 | 44.0 ± 1.5 | 71.7 ± 1.6 |
| Concatenation, trained with real clouds | 55.5 ± 0.8 | 47.9 ± 1.5 | 71.4 ± 0.5 |
| SMAGNet, trained with real clouds | 52.7 ± 0.4 | 46.6 ± 1.2 | 63.4 ± 0.2 |
| Radar only, trained with real clouds | 50.7 ± 1.1 | 46.1 ± 0.4 | 55.6 ± 0.3 |
| Cross-attention, no real clouds | 51.1 ± 0.2 | 36.4 ± 1.9 | **78.8 ± 0.5** |
| Tile Otsu + HAND (NRSC/ISRO style) | 48.0 | 48.0 | 54.2 |
| Otsu on VV (IIT Roorkee style) | 46.1 | 44.1 | 51.6 |
| Otsu on VV and VH + change (Kosi style) | – | – | 40.7 |

The first two columns use labels drawn on radar, and the last column uses labels drawn with optical images. The two groups cannot be compared with each other.

- **Over the whole image, the model beats the NRSC-style rule by 9.6 points** [3.3, 16.1] (p = 0.019). Only under cloud they are level: +1.1 [−9.4, 12.7].
- **Learning under real clouds helps here too:** +5.1 [1.7, 11.1] against the control under cloud (p = 0.010).
- **There is a cost in clear sky.** The model scores 8.6 points lower than without the additional floods (interval −17.7 to 0.0). The control loses 7.1 points, so the clouds are not the main reason. The different kind of label is a possible one.
- **This is not a blind test.** We added training under real clouds after seeing a weak first result on these chips. The independent evidence is Section 4.3. All chips also show a single flood.

### 4.5 Other experiments

All experiments in this section except the ablations and the two single inputs have three seeds.

- **Self-training.** Three of our models label the 4,160 weak chips again, and a new model learns from these labels. The scores rise by 1.2 points in clear sky, 2.2 at 50 % and 1.9 at 100 % realistic cloud, which is not a clear difference (all intervals include zero). For the radar-only model the gain is 3.4 points [0.1, 8.4], which does not hold after correction for multiple comparisons (p = 0.39).
- **Before-flood radar and water history** as extra inputs add nothing measurable to the fusion model (at most 0.3 points on average).
- **SMAGNet with the same self-training labels** stays behind ours on Sen1Floods11: 81.5 ± 0.3 against 86.7 ± 0.1 in clear sky (+5.2 [2.1, 9.8]) and +6.3 [1.4, 12.2] at 50 % realistic cloud. It uses its published inputs here.
- **On the C2S-MS benchmark itself,** ours reaches 81.2 ± 0.5 and SMAGNet 80.0 ± 0.5. The difference is not clear (+1.2 [−0.2, 2.6]). The published SMAGNet value is 86.5, with a different split and longer training.
- **Without training under real clouds,** but with self-training, SMAGNet is **better** than ours on the seven unseen floods: 83.6 against 81.1 over all pixels (−2.5 [−4.6, −0.6], p = 0.022). The order depends on the test set, which again speaks against a claim about the design.

**Ablations:** cross-attention, `hand` labels, one seed, water IoU (%).

| Version | Clear | 50 % realistic | 100 % realistic | Bolivia, clear |
|---|---:|---:|---:|---:|
| Full model | 86.2 | 77.0 | 69.5 | 82.2 |
| Without cloud augmentation and optical dropout | 86.6 | 49.5 | 48.6 | 82.6 |
| Without terrain | 85.9 | 76.0 | 66.8 | 81.6 |
| Raw bands only | 85.4 | 76.3 | 69.1 | 73.6 |
| Without radar head | 84.4 | 75.9 | 67.4 | 81.3 |
| Without reliability gate | 85.5 | 77.2 | 68.5 | 81.3 |

Training with synthetic clouds has by far the largest effect. It was just as clear in our earlier run (77.3 with it and 43.5 without it at 50 % realistic cloud). The other differences are within what a repeated run can change, so they are not evidence for or against a component. This includes the reliability gate. One exception may be the engineered features on the unseen Bolivia chips: raw bands score lower there in both of our runs (73.6 against 82.2, and 67.8 against 77.0). With 15 chips and one seed per run, this is a hint and not a result.

**Weak labels.** Labels from the radar threshold are the worst setting: cross-attention scores 57.7 with them and 82.4 with optical-index labels in clear sky (first seed).

## 5. Case study: Bihar, monsoon 2021

We mapped a 15 × 15 km area of the Kosi and Darbhanga plains on 13 Sentinel-1 dates from June to October 2021. **Hydroperiod** is the share of these dates on which a pixel is mapped as water. The optical image is not used, so that dates with and without a clear optical image are comparable. These maps use the variant with the highest validation score: self-training with the before-flood radar and water history as extra inputs, without training under real clouds.

![Hydroperiod and seasonal flooding in Bihar](../run3_results/final/fig_hydroperiod.png)

The mapped water area rises from 21 km² on 3 June to a peak of 166 km² on 21 July, falls to 56 km² on 1 October, and rises again to 104 km² on 25 October. We have not checked the cause of the second rise.

![Mapped water area over the season](../run3_results/final/fig_water_area.png)

There are no hand labels here, so we compared three maps on the clear pixels of the seven dates that had a usable optical image within three days:

| Map | Total water area on clear pixels | Relative to the water index |
|---|---:|---:|
| Water index (MNDWI > 0) | 701 km² | 100 % |
| Our model, radar and optical | 534 km² | 76 % |
| Our model, radar image only | 397 km² | 57 % |

A simple index can mark wet ground as water: on the labelled test chips, a similar rule (NDWI or MNDWI above 0) has a precision of only 67 %. The true gap is therefore probably smaller. Even so, the hydroperiod map is best read as a low estimate.

## 6. Discussion

1. **Training data matters more than network design.** More floods with radar-based labels and real clouds change the score under cloud by 17.5 points. Replacing cross-attention with concatenation changes it by 0.1.
2. **Synthetic clouds are necessary but not sufficient.** Without them, fusion collapses under synthetic cloud. With them alone, it is still weak under real cloud. Studies that test only with synthetic clouds may be too optimistic.
3. **Fair comparison changes the conclusion.** With its published inputs, SMAGNet is 5.8 points behind in clear sky. With equal inputs, the gap is 2.3 points and not clear.
4. **Learned fusion is useful for Indian floods, but not under thick cloud.** There, a good threshold rule with terrain is as accurate as our model on this flood.
5. **Fusion has no advantage in clear sky.** An optical model is enough when the image is cloud-free.

## 7. Limitations

- The Indian test covers one flood, and it is not blind (Section 4.4).
- The labels of C2S-MS were drawn on radar and favour radar. The labels of Sen1Floods11 were drawn with clear optical images and favour optical input.
- In the control experiment, the effect of more places and the effect of the other label type are mixed.
- One flood holds most of the water under cloud in Section 4.3.
- The earlier methods are trained with our recipe. Longer or different training could improve them, above all Prithvi.
- Repeating a run with the same seed changed the score by up to 3.5 points, because GPU training is not exactly repeatable.
- The test split has 90 chips and Bolivia has 15. The ablations have one seed.
- The Copernicus DEM was edited over known water bodies, so terrain carries some information about permanent water.
- Radar and optical images can miss water under dense vegetation, and flooded rice fields look like flood water.
- The Bihar maps were not compared with Copernicus EMS flood outlines, as the proposal had planned.

## 8. Conclusion

Fusing radar and optical imagery makes flood maps robust to partial cloud. On floods that the model has never seen, the largest improvement came from the training data: more floods, labels that reach under the clouds, and the real clouds themselves. The fusion block made no measurable difference. On an Indian flood kept out of training, the model is clearly better than threshold rules over the whole image and level with the best rule under cloud. The most useful next step is a second Indian flood with careful hand labels.

## Reproducibility

The full experiment is in [`monsoon_flood_mapping.ipynb`](../monsoon_flood_mapping.ipynb). Tables and figures are in [`run3_results/final/`](../run3_results/final), and an earlier complete run in [`run2_results/`](../run2_results). [`COMPARISON_PLAN.md`](COMPARISON_PLAN.md) lists the published scores, their sources and the claims that the results support. A plain-language explanation is in [`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md).

## References

_To do before submission: check every reference and published value against the final version of the paper._

1. D. Bonafilia, B. Tellman, T. Anderson, E. Issenberg. Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 2020.
2. J.-F. Pekel, A. Cottam, N. Gorelick, A. S. Belward. High-resolution mapping of global surface water and its long-term changes. Nature, 2016.
3. Li et al. Assessment of a new GeoAI foundation model for flood inundation mapping. 2023. [arXiv:2309.14500](https://arxiv.org/abs/2309.14500)
4. Szwarcman et al. Prithvi-EO-2.0. 2024. [arXiv:2412.02732](https://arxiv.org/abs/2412.02732)
5. Gherib et al. GL-FCR. Remote Sensing 18, 3674, 2026.
6. Lee and Li. SMAGNet. ISPRS Journal of Photogrammetry and Remote Sensing 232, 492–508, 2026. [arXiv:2601.00123](https://arxiv.org/abs/2601.00123)
7. C2S-MS Floods. Cloud to Street and Microsoft, CC BY 4.0. [AWS Open Data](https://registry.opendata.aws/c2smsfloods/)
8. Chimata et al. NHESS 25, 2455–2472, 2025. [Link](https://nhess.copernicus.org/articles/25/2455/2025/)
9. Soudagar and Thakur. ISPRS Archives XLVIII-G-2025, 1367, 2025. [PDF](https://isprs-archives.copernicus.org/articles/XLVIII-G-2025/1367/2025/isprs-archives-XLVIII-G-2025-1367-2025.pdf)
10. Pinheiro et al. Spatial Information Research, 2023. [doi:10.1007/s41324-023-00555-9](https://doi.org/10.1007/s41324-023-00555-9)
