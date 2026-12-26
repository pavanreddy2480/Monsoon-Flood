# Version 3 results after two sessions (interim)

**Do not cite these numbers as final.** 100 of 173 planned runs are finished. The number of seeds is given in every table. Files: [`session2`](session2) (all finished runs, use these) and [`session1`](session1) (older).

Water IoU in %. "Synthetic cloud" is opaque simulated cloud that the model is not told about.

## 1. New floods with real clouds (the independent test)

455 chips of 7 floods that were not used for training, model selection or thresholds. The control uses the same chips, but the area under real cloud is left out of the training.

| Model | Seeds | All pixels | Only under real cloud |
|---|---:|---:|---:|
| **Cross-attention, trained with real clouds** | 1 | **89.2** | **85.7** |
| The same, control | 1 | 86.5 | 81.1 |
| Cross-attention, hand labels only | 3 | 81.8 ± 1.5 | 68.1 ± 4.8 |
| Radar only, trained with real clouds | 1 | 85.2 | 84.8 |
| Otsu on VV | – | 39.9 | 59.3 |

* Real clouds against control: **+4.6 [2.3, 7.6]** under cloud and +2.8 [1.2, 4.8] over all pixels (p = 0.002 after correction). Over whole floods the intervals are [1.5, 16.5] and [−0.2, 4.1].
* Per flood, it is better than the control in five of the six floods with water under cloud, and worse in one (Congo, 60.0 against 79.7).
* Under cloud it is level with radar only (+1.0 [−0.5, 2.9]). Fusion helps over the whole image (+4.0 [2.6, 5.8]).
* SMAGNet and concatenation have not been trained with real clouds for this test yet. They are in the next session.

## 2. India, no Indian chip in training (68 chips, Assam 2016)

| Model | Seeds | Real monsoon clouds, all pixels | Only under real cloud | Clear sky, hand labels |
|---|---:|---:|---:|---:|
| **Cross-attention, trained with real clouds** | 1 | **57.7** | **49.6** | 70.4 |
| The same, control | 1 | 57.1 | 45.3 | 72.4 |
| Concatenation, trained with real clouds | 1 | 56.3 | 49.5 | 72.0 |
| SMAGNet, trained with real clouds | 1 | 52.9 | 47.9 | 63.4 |
| Cross-attention, no real clouds | 2 | 51.2 ± 0.3 | 36.2 ± 2.6 | **78.5 ± 0.1** |
| Tile Otsu + HAND (NRSC/ISRO style) | – | 48.0 | 48.0 | 54.2 |
| Otsu on VV (IIT Roorkee style) | – | 46.1 | 44.1 | 51.6 |

* Over the whole image it beats the NRSC-style rule by 9.7 [3.3, 16.3] (p = 0.019). Only under cloud it is level with it: +1.6 [−8.9, 13.4].
* It loses about 8 points in clear sky on the hand labels, though this is not a clear difference (interval −17.3 to 0.7). The control loses about 6, so most of the loss comes from the other places or the other kind of label, and not from the clouds.
* The idea was added after the weak first result on these chips, so this is not a blind test.

## 3. Earlier methods on Sen1Floods11 (same 252 hand-labelled chips, same recipe)

| Model | Seeds | Clear | 50 % synthetic cloud | 100 % synthetic cloud |
|---|---:|---:|---:|---:|
| Cross-attention (ours) | 3 | 85.6 ± 0.5 | 77.1 ± 0.2 | 69.2 ± 0.2 |
| Concatenation (ours) | 3 | 85.3 ± 1.0 | 76.1 ± 1.3 | 67.8 ± 1.2 |
| SMAGNet, published inputs | 2 | 79.6 ± 0.8 | 71.2 ± 0.1 | 65.4 ± 0.1 |
| SMAGNet, with all our inputs | 2 | 83.1 ± 0.0 | 74.7 ± 0.3 | 68.3 ± 0.4 |
| SegFormer-B2 (optical) | 2 | 83.4 ± 0.0 | 64.2 ± 0.4 | 0.0 |
| Prithvi-EO-2.0 300M (optical) | 2 | 79.4 ± 0.4 | 67.1 ± 0.4 | 4.5 ± 3.6 |
| U-Net, optical, trained on clear images only | 2 | **86.2 ± 0.1** | 20.8 ± 1.1 | 8.9 ± 1.4 |

* Ours beats SMAGNet as published in clear sky (+6.0) and at 50 % cloud (+5.8). With all our inputs SMAGNet comes within 2.5 [−0.5, 7.0], which is **not a clear difference**. More than half of the gap comes from the inputs.
* **In clear sky a plain optical U-Net is as good as ours or better.** The case for fusion is cloud, not clear sky.
* That U-Net scores 86.2 here and 84.0 in the literature, so our values must not be set directly against published ones.
* Cross-attention still ties with concatenation in every test.
* Self-training adds 1.0 to 2.7 points, which is not a clear difference. Water history and the before-flood radar add nothing for the fusion model.
* On SMAGNet's own dataset (C2S-MS, 1 seed) ours has 81.6 and SMAGNet 79.6, also not a clear difference. The published SMAGNet value is 86.5, with another split and longer training.
* With self-training and no real clouds in training, SMAGNet was better than ours on the unseen floods (83.3 against 81.1, p = 0.048).

---

## First session (older, partial)

**Interim results: do not cite these numbers as final.** 54 of 146 planned runs are finished. Of these, 45 repeat the version 2 models and 9 are new. Every new model has **one seed**, so differences of one or two points may be chance.

Water IoU in %. "Realistic cloud" is opaque synthetic cloud that the model is not told about. All models in the first table use the 252 hand-labelled chips.

| Same data, same training recipe | Seeds | Clear | 50 % realistic cloud | 100 % realistic cloud |
|---|---:|---:|---:|---:|
| Cross-attention (ours) | 3 | 85.6 ± 0.5 | 77.1 ± 0.2 | 69.2 ± 0.2 |
| Concatenation (ours) | 3 | 85.3 ± 1.0 | 76.1 ± 1.3 | 67.8 ± 1.2 |
| Early fusion (ours) | 3 | 84.8 ± 1.2 | 77.4 ± 1.1 | 68.2 ± 1.4 |
| SMAGNet | 1 | 79.1 | 71.1 | 65.4 |
| SegFormer-B2 (optical) | 1 | 83.3 | 64.5 | 0.0 |
| Prithvi-EO-2.0 300M (optical) | 1 | 79.7 | 66.7 | 1.9 |
| FCN-ResNet50 (radar) | 1 | 66.9 | 66.9 | 66.9 |

| Version 3 ideas, cross-attention | Seeds | Clear | 50 % realistic cloud | 100 % realistic cloud |
|---|---:|---:|---:|---:|
| Version 2 recipe | 3 | 85.5 ± 0.4 | 77.2 ± 0.9 | 67.9 ± 1.7 |
| Self-training + hand labels | 1 | 86.5 | 79.2 | 69.6 |
| The same + before-flood radar + water history | 1 | 86.8 | 79.7 | 70.7 |

| India, no Indian chip in training, 68 chips | Clear | 50 % realistic cloud | 100 % realistic cloud | Real monsoon clouds, all pixels | Real monsoon clouds, only under cloud |
|---|---:|---:|---:|---:|---:|
| Cross-attention (ours), 1 seed | 78.6 | 63.6 | 51.4 | 50.9 | **34.4** |
| Tile Otsu + HAND (NRSC/ISRO style) | 54.2 | 54.2 | 54.2 | 48.0 | **48.0** |
| Otsu on VV (IIT Roorkee style) | 51.6 | 51.6 | 51.6 | 46.1 | **44.1** |

The real-cloud columns use the C2S-MS radar labels and the others use the Sen1Floods11 hand labels, so the two groups of columns cannot be compared with each other. The Otsu values for real clouds were computed separately after the session, with the code that is now in the notebook.

### What to be careful about in the first session

- **SMAGNet does not get the same inputs.** Its published design uses VV, VH and four optical bands, without short-wave infrared or terrain. The gap may come partly from the inputs. The next session adds SMAGNet with all our inputs.
- **Prithvi scores below its published 82.2 to 83.1 %** in clear sky. Our training recipe, input band and decoder differ from the authors'. The recipe check with clear images only has not run yet.
- **Clear-sky claims against optical-only methods must wait** for that check, because model selection here also counts cloudy images.
- **Under real Indian clouds our model is worse than both radar rules.** One possible reason is that the synthetic clouds do not prepare it well enough for real ones. The next session tests this by training under real clouds from other floods, with a control.
- The improvements from version 3 are not yet larger than chance after correction for multiple comparisons.
- A repeated run with the same seed can differ by up to about 3.5 points, because GPU training is not exactly repeatable.
