# Monsoon-Flood

Cloud-robust flood mapping that fuses Sentinel-1 radar and Sentinel-2 optical images with reliability-gated cross-attention. Everything is in one notebook: [`monsoon_flood_mapping.ipynb`](monsoon_flood_mapping.ipynb).

New here? [`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md) explains the whole project in simple words, with real data samples and diagrams.

## Run on Kaggle
1. Create a notebook with **File → Import Notebook** and upload `monsoon_flood_mapping.ipynb`.
2. In **Settings**, choose **Accelerator: GPU T4 x2** and turn **Internet: On**.
3. **Attach the output of your earlier sessions** with **Add Input → Your Work**. The notebook looks for finished runs before anything else and stops at once if it finds none. To train everything from zero on purpose, set `START_FRESH = True` in Section 1.
4. Optional: set `QUICK = True` in Section 1 and run all cells. This is a short check on a few chips; its scores mean nothing.
5. Set `QUICK = False` and use **Save Version → Save & Run All**.
6. If the summary at the end does not list all runs as finished, open a new session, attach the output of the last version, and run again. Finished runs are skipped, and most interrupted runs continue from their last checkpoint.

**Status:** all runs are finished, so nothing has to be trained again. A full repeat from zero takes about four sessions. No new run starts after `TIME_BUDGET_H` (10 hours), so that the tables and figures are always made. With two GPUs, two models train at the same time.

## Version 3: comparison with earlier work
**Finished:** see the [final results](run3_results/README.md). Version 3 rebuilds SMAGNet, SegFormer-B2, Prithvi-EO-2.0 and an FCN and trains them on the same chips as our model. It also tests on real clouds, tests on India without any Indian training chip, and adds self-training, a before-flood radar image and water history. The [comparison plan](docs/COMPARISON_PLAN.md) explains the design, the published results and which claims the results can support.

**Read the [project report (draft)](docs/REPORT.md)** for the method, results and limitations.

## Main results
Water IoU in %, mean ± SD over three seeds. The [results page](run3_results/README.md) has all tables, intervals and caveats.

**Seven floods that were not used in training, with real clouds (455 chips)**

| Model | Whole image | Only under real cloud |
|---|---:|---:|
| Cross-attention, hand labels only | 81.8 ± 1.5 | 68.1 ± 4.8 |
| Control: more floods, cloudy areas left out | 87.5 ± 1.0 | 82.3 ± 1.4 |
| **Cross-attention, more floods with real clouds** | **88.7 ± 0.5** | **85.6 ± 0.4** |
| Concatenation, same training | 88.7 ± 0.4 | 85.5 ± 0.6 |
| SMAGNet, same training | 87.6 ± 0.6 | 86.2 ± 0.8 |

**An Indian flood that was not used in training, with real monsoon clouds (Assam 2016, 68 chips)**

| Model | Whole image | Only under real cloud |
|---|---:|---:|
| **Cross-attention, more floods with real clouds** | **57.6 ± 0.1** | **49.1 ± 0.4** |
| SMAGNet, same training | 52.7 ± 0.4 | 46.6 ± 1.2 |
| Threshold rule, NRSC/ISRO style | 48.0 | 48.0 |

![IoU against synthetic cloud cover on Sen1Floods11](run3_results/final/fig_cloud_curves_ft.png)

- **Training data matters more than the network design.** More floods, radar-based labels and real clouds add 17.5 points under cloud on new floods. The clouds themselves explain 3.3 of them.
- **Cross-attention and concatenation are tied** in every comparison. SMAGNet is not clearly behind when it gets the same inputs.
- **In clear sky an optical-only U-Net is as good** (86.2 against 85.6 on Sen1Floods11). Fusion pays off under cloud.
- The Bihar flood-duration map uses the radar image without the optical one and probably misses water. On clear dates it finds 57 % of the area that a simple water index marks. The index itself tends to mark too much.

Tables and figures are in [`run3_results/final/`](run3_results/final). An earlier complete run is in [`run2_results/`](run2_results).

## What it does
- Downloads [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (about 35 GB) and [C2S-MS Floods](https://registry.opendata.aws/c2smsfloods/), and packs them into a cache of about 20 GB.
- Builds radar, optical and terrain features, and adds synthetic clouds with real cloud shapes from Indian monsoon scenes.
- Trains five models (SAR only, optical only, early fusion, concatenation, cross-attention) on weak labels, hand labels, and weak labels followed by hand fine-tuning, with three seeds each.
- Scores them on hand labels at 0–100 % cloud cover, with bootstrap intervals, ablations, an unseen location (Bolivia) and per-event results.
- Checks that nothing of the ground is visible through the synthetic clouds.
- Maps flood duration over the 2021 monsoon in Bihar. Assam and the Sundarbans can be selected.

## Output
`results.zip` holds the tables, figures, `summary.txt` and the hydroperiod GeoTIFFs. Model weights and per-run scores are in `runs/`.

## Versions
- **Version 2:** opaque synthetic clouds, a supervised reliability gate, a radar head, better pre-training labels, and a flood-duration map that uses radar on every date.
- **Version 1:** its "realistic cloud" scores are not valid, because the synthetic clouds let 3 % of the ground signal through. Do not use them.
