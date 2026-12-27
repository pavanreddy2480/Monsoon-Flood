# Version 3 results (final)

**All 179 planned runs are finished**, with three seeds each unless a table says otherwise. The ablations and the SegFormer and Prithvi rows of the scoring check have one seed. Files: [`final`](final). The folders `session1` to `session3` hold the older, partial results.

Water IoU in %, mean ± standard deviation over seeds. Differences are given with a 95 % interval over chips; p-values are Holm-corrected. "Synthetic cloud" is opaque simulated cloud that the model is not told about.

## 1. New floods with real clouds (the independent test)

455 chips of 7 floods that were not used for training, model selection or thresholds. The control uses the same chips, but the area under real cloud is left out of the training.

| Model | All pixels | Only under real cloud |
|---|---:|---:|
| Cross-attention, hand labels only | 81.8 ± 1.5 | 68.1 ± 4.8 |
| Cross-attention, more floods, clouds left out (control) | 87.5 ± 1.0 | 82.3 ± 1.4 |
| **Cross-attention, more floods with real clouds** | **88.7 ± 0.5** | **85.6 ± 0.4** |
| Concatenation, same training | 88.7 ± 0.4 | 85.5 ± 0.6 |
| SMAGNet, same training | 87.6 ± 0.6 | 86.2 ± 0.8 |
| Radar only, same training | 85.0 ± 0.7 | 84.4 ± 0.7 |
| Radar only, hand labels only | 80.4 ± 2.9 | 78.0 ± 3.9 |
| Otsu on VV (no training) | 39.9 | 59.3 |

* The whole change brings **+17.5 [11.5, 24.7]** under cloud. About 14 of these points come from the additional floods and their radar-based labels (the control), and **+3.3 [1.6, 5.4]** (p = 0.003) from learning under real clouds.
* If whole floods are resampled instead of chips, the cloud effect keeps its sign under cloud ([1.0, 13.5]) but not over all pixels (+1.2, [−0.5, 2.1]).
* Per flood it is better than the control in five of the six floods with water under cloud, and worse in one (Congo, 64.8 against 81.0).
* **The network design hardly matters here.** Concatenation is equal. SMAGNet is 1.1 lower over all pixels (p = 0.038, but the interval over floods includes zero) and 0.6 higher under cloud (not a clear difference).
* Under cloud, fusion is not clearly better than radar only (+1.2 [−0.4, 3.5]). Over the whole image it is (+3.7 [2.2, 5.6]).

## 2. India, no Indian chip in training (68 chips, Assam 2016)

| Model | Real monsoon clouds, all pixels | Only under real cloud | Clear sky, hand labels |
|---|---:|---:|---:|
| **Cross-attention, trained with real clouds** | **57.6 ± 0.1** | **49.1 ± 0.4** | 70.2 ± 1.6 |
| The same, control | 56.5 ± 0.7 | 44.0 ± 1.5 | 71.7 ± 1.6 |
| Concatenation, trained with real clouds | 55.5 ± 0.8 | 47.9 ± 1.5 | 71.4 ± 0.5 |
| SMAGNet, trained with real clouds | 52.7 ± 0.4 | 46.6 ± 1.2 | 63.4 ± 0.2 |
| Cross-attention, no real clouds | 51.1 ± 0.2 | 36.4 ± 1.9 | **78.8 ± 0.5** |
| Tile Otsu + HAND (NRSC/ISRO style) | 48.0 | 48.0 | 54.2 |
| Otsu on VV (IIT Roorkee style) | 46.1 | 44.1 | 51.6 |

* Over the whole image it beats the NRSC-style rule by **9.6 [3.3, 16.1]** (p = 0.019) and SMAGNet by 4.9 [1.1, 9.1] (p = 0.034). SMAGNet has fewer inputs in this test.
* Real clouds against control, only under cloud: **+5.1 [1.7, 11.1]** (p = 0.010).
* Only under cloud it is level with the NRSC-style rule: +1.1 [−9.4, 12.7].
* In clear sky it is 8.6 points lower than without the additional floods (interval −17.7 to 0.0). The control loses 7.1, so most of this comes from the other floods or the radar-based labels.
* The idea was added after the weak first result on these chips, so this is not a blind test. All chips show one flood.

## 3. Earlier methods on Sen1Floods11 (same 252 hand-labelled chips, same recipe)

| Model | Clear | 50 % synthetic cloud | 100 % synthetic cloud |
|---|---:|---:|---:|
| **Cross-attention (ours)** | 85.6 ± 0.5 | **77.1 ± 0.2** | **69.2 ± 0.2** |
| Concatenation (ours) | 85.3 ± 1.0 | 76.1 ± 1.3 | 67.8 ± 1.2 |
| SMAGNet, with all our inputs | 83.2 ± 0.2 | 74.7 ± 0.2 | 68.4 ± 0.3 |
| SMAGNet, published inputs | 79.8 ± 0.6 | 71.2 ± 0.1 | 65.4 ± 0.1 |
| SegFormer-B2 (optical) | 83.2 ± 0.3 | 64.4 ± 0.4 | 0.0 |
| Prithvi-EO-2.0 300M (optical) | 78.7 ± 1.4 | 67.1 ± 0.3 | 3.7 ± 3.0 |
| FCN-ResNet50 (radar) | 67.4 ± 1.0 | 67.4 ± 1.0 | 67.4 ± 1.0 |
| U-Net, optical, trained on clear images only | **86.2 ± 0.1** | see `all_runs.csv` | see `all_runs.csv` |

* At 50 % cloud ours beats SMAGNet as published (+5.9), SegFormer (+12.8), Prithvi (+10.0) and the radar FCN (+9.7), all with p ≤ 0.011.
* SMAGNet with all our inputs is 2.3 to 2.4 points lower, which is **not a clear difference** ([−0.1, 6.8] clear, [−0.4, 6.8] at 50 % cloud).
* **In clear sky an optical U-Net is as good as ours or slightly better** (+0.6 [0.0, 1.3], p = 0.085). The case for fusion is cloud, not clear sky.

**Does our scoring agree with published values?** Trained and scored on clear images only:

| Model | Published | Here |
|---|---:|---:|
| U-Net, ResNet-34 | 84.0 | 86.2 ± 0.1 |
| SegFormer-B2 | 83.4 ± 0.3 | 85.2 (1 seed) |
| Prithvi-EO-2.0 300M | 82.2 to 83.1 | 79.9 (1 seed) |

U-Net and SegFormer come out about 2 points above the literature and Prithvi 2 to 3 points below. **Our Prithvi is therefore weaker than the authors' own, and a claim to beat Prithvi in clear sky is not safe.** Under heavy cloud the gap is far larger than this. Scores measured here must not be set directly against published ones.

## 4. Other findings

* Cross-attention and concatenation are not clearly different in any planned comparison.
* Self-training adds 1.2 to 2.2 points, not a clear difference. Water history and the before-flood radar add nothing measurable for the fusion model.
* On C2S-MS itself ours has 81.2 ± 0.5 and SMAGNet 80.0 ± 0.5, not a clear difference (+1.2 [−0.2, 2.6]). The published SMAGNet value is 86.5, with another split and longer training.
* With self-training and **without** real clouds in training, SMAGNet is better than ours on the 7 new floods (83.6 against 81.1, p = 0.022).
* Ablations (one seed): without synthetic clouds in training, the score at 50 % synthetic cloud falls from 77.0 to 49.5. Removing the gate, the radar head, terrain or the engineered features changes scores by no more than a repeated run can, except on Bolivia, where raw bands score 73.6 and the full model 82.2.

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
