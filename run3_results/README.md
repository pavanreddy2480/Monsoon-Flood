# Version 3 results, first session (partial)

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

## What to be careful about

- **SMAGNet does not get the same inputs.** Its published design uses VV, VH and four optical bands, without short-wave infrared or terrain. The gap may come partly from the inputs. The next session adds SMAGNet with all our inputs.
- **Prithvi scores below its published 82.2 to 83.1 %** in clear sky. Our training recipe, input band and decoder differ from the authors'. The recipe check with clear images only has not run yet.
- **Clear-sky claims against optical-only methods must wait** for that check, because model selection here also counts cloudy images.
- **Under real Indian clouds our model is worse than both radar rules.** One possible reason is that the synthetic clouds do not prepare it well enough for real ones. The next session tests this by training under real clouds from other floods, with a control.
- The improvements from version 3 are not yet larger than chance after correction for multiple comparisons.
- A repeated run with the same seed can differ by up to about 3.5 points, because GPU training is not exactly repeatable.
