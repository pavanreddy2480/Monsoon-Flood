# Monsoon-Flood

Cloud-robust flood mapping that fuses Sentinel-1 radar and Sentinel-2 optical images with reliability-gated cross-attention. Everything is in one notebook: [`monsoon_flood_mapping.ipynb`](monsoon_flood_mapping.ipynb).

New here? [`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md) explains the whole project in simple words, with real data samples and diagrams.

## Run on Kaggle
1. Create a notebook with **File → Import Notebook** and upload `monsoon_flood_mapping.ipynb`.
2. In **Settings**, choose **Accelerator: GPU T4 x2** and turn **Internet: On**. No dataset has to be attached.
3. First set `QUICK = True` in Section 1 and run all cells. This is a short check on a few chips; its scores mean nothing.
4. Set `QUICK = False` and use **Save Version → Save & Run All**.
5. If the session ends before all runs finish, open a new session, attach the previous version's output (**Add Input → Your Work**), and run again. Finished runs are skipped, and an interrupted run continues from its last checkpoint (saved 8 times per run).

Training stops starting new runs after `TIME_BUDGET_H` (10 hours), so the tables and figures are always made. The first log line of each run shows its speed. With two GPUs, two models train at the same time.

## What it does
- Downloads [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (about 35 GB) and packs it into a 12 GB cache.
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
