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

**Time:** after the third version 3 session about 7 hours remain, so **one more session** finishes everything. Attach the latest output. The experiments behind the main claims are already complete. No new run starts after `TIME_BUDGET_H` (10 hours), so that the tables and figures are always made. With two GPUs, two models train at the same time.

## Version 3: comparison with earlier work
**Partly run:** see the [results so far](run3_results/README.md). The main experiments are complete. Version 3 rebuilds SMAGNet, SegFormer-B2, Prithvi-EO-2.0 and an FCN and trains them on the same chips as our model. It also tests on real clouds, tests on India without any Indian training chip, and adds self-training, a before-flood radar image and water history. The [comparison plan](docs/COMPARISON_PLAN.md) explains the design, the published results and which claims the results can support.

**Read the [project report (draft)](docs/REPORT.md)** for the method, results and limitations.

## Results (run 2)
Water IoU in % on the 90 official test chips. Weak pre-training, then hand fine-tuning; mean ± SD over three seeds. "Realistic" clouds are opaque, and the model is not told where they are.

| Model | Clear | 50 % realistic cloud | 100 % realistic cloud | Bolivia (unseen), clear |
|---|---|---|---|---|
| SAR only | 67.3 ± 1.0 | 67.3 ± 1.0 | 67.3 ± 1.0 | 51.9 ± 8.0 |
| Optical only | 85.5 ± 0.5 | 67.0 ± 0.6 | 4.9 ± 6.0 | 83.0 ± 0.1 |
| Early fusion | 84.8 ± 0.1 | 77.1 ± 0.6 | 67.1 ± 0.6 | 81.7 ± 0.5 |
| Concatenation | 86.2 ± 0.2 | 76.7 ± 0.3 | 67.9 ± 1.1 | 81.7 ± 1.2 |
| Cross-attention (ours) | 85.9 ± 0.7 | 77.9 ± 0.6 | 68.2 ± 0.5 | 82.3 ± 0.5 |

![IoU against cloud cover](run2_results/fig_cloud_curves_ft.png)

- At 50 % cloud, cross-attention beats SAR-only and optical-only by 10–11 points (95 % intervals exclude zero).
- Cross-attention and concatenation are tied: every interval includes zero.
- Training with synthetic clouds matters most. Without it, IoU at 50 % realistic cloud falls from 77.3 to 43.5 (hand labels, one seed).
- The Bihar flood-duration map uses radar only and probably misses water. On clear dates it finds 57 % of the area that a simple water index marks, and fusion finds 78 %. The index itself tends to mark too much.

All tables and figures are in [`run2_results/`](run2_results).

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
