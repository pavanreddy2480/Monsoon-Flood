# How we compare with earlier work

This page explains which earlier studies we compare with, how the comparison is kept fair, and which claims the results can support in a paper. The experiments are in Sections 16 to 19 of [`monsoon_flood_mapping.ipynb`](../monsoon_flood_mapping.ipynb) (version 3).

**Status: all 179 runs are finished.** The [results](../run3_results/README.md) say which claims hold and which do not.

## 1. Why published numbers are not enough

Papers on the same dataset differ in input bands, image size, training labels, training recipe and the way scores are averaged. In one 2026 study, the choice of input explains about 95 % of the variation in the scores and the model design about 1 % [6]. A table of published numbers can therefore show the general level, but it cannot show that one method is better than another.

We compare in three ways:

| Comparison | What is equal | What it can show |
|---|---|---|
| Published numbers, same test split | Test chips only | Our scores are at a realistic level |
| Earlier methods **rebuilt** in our notebook | Chips, labels, training steps, clouds, model selection, scoring | Which design is better |
| Our models on the **benchmark of the closest earlier method** | Their dataset, split rule and cloud test | The result does not depend on our own benchmark |

## 2. Published results

### Sen1Floods11, official test split, clear sky

| Method | Input | Test water IoU (%) | Bolivia (%) | Read in |
|---|---|---:|---:|---|
| U-Net | Optical | 84.0 | 70.6 | [1] |
| Prithvi 1.0 | Optical | 82.0 | 76.6 | [1] |
| Prithvi-EO-2.0 300M | Optical | 82.2 ± 0.6 | – | [2] |
| Prithvi-EO-2.0 600M-TL | Optical | 83.1 ± 0.5 | – | [2] |
| Prithvi-CAFE | Optical | 83.4 | 81.4 | [3] |
| SegFormer-B2 | Optical | 83.4 ± 0.3 | 80.7 ± 0.5 | [4] |
| Prithvi-EO-2.0 + GL-FCR | Optical | 83.1 ± 0.5 | 81.5 ± 0.3 | [4] |
| SegFormer-B2 + radar CNN | Radar + optical | 83.5 | 81.3 | [4] |
| TerraMind-B | Radar + optical | 80.6 | 76.7 | [4] |
| Attention U-Net, 256 px | Radar + optical | 76.3 ± 0.6 | – | [6] |
| Attentive U-Net | Radar | 67.2 | – | [5] |
| Fusion network | Radar, DEM, permanent water | 69.5 | – | [5] |
| TerraMind-B + GL-FCR | Radar | 68.8 | 69.9 | [4] |

**Ours for reference (final results):** cross-attention 85.5 ± 0.4 and concatenation 85.9 ± 1.4 on the test split with the same label setting as before, and 86.7 ± 0.1 and 86.6 ± 0.3 with self-training. Cross-attention scores 82.1 ± 1.3 on Bolivia (80.7 ± 1.2 with self-training). Our models use radar and optical input, about 4,160 weakly labelled chips in addition to the hand labels, and test-time averaging over four flips. Most methods in the table use less, so a higher score is not proof of a better design.

### Missing optical data: SMAGNet, the closest earlier method

SMAGNet [7] also fuses radar and optical data with gates, and also removes 25 to 100 % of the optical image. Test water IoU (%) on C2S-MS Floods, as published:

| Optical data removed | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---:|---:|---:|---:|---:|
| SMAGNet | 86.5 | 84.7 | 83.1 | 81.2 | 79.5 |

These values cannot be compared with our Sen1Floods11 scores. The dataset is different, and its water labels were drawn on the radar image, which favours radar.

**This matters for the paper.** Gated fusion that stays accurate when optical data is missing is already published. We should not claim that idea as new.

### Studies of Indian floods

| Study | Area | Method | Reported result | Can we repeat it? |
|---|---|---|---|---|
| Ghosh et al. 2024 [8] | Bihar 2021, Kerala 2018 | U-Net++ on radar | IoU 74.7 % (Bihar), 74.1 % (Kerala) | Their hand labels do not appear to be public |
| Rapid mapping study, 2021 [9] | Kerala 2018 | U-Net on radar | IoU up to 88 % | Reference mask was put on the Zenodo test server; we have not checked that it still exists |
| Chimata et al. 2025, NRSC/ISRO [10] | Assam, Bihar, Andhra Pradesh, Uttar Pradesh | Otsu per tile + height above drainage | Extent accuracy above 90 % (Bihar, Uttar Pradesh) | Method yes; code and data not public |
| Soudagar and Thakur 2025, IIT Roorkee [11] | Patna 2023 | Otsu on VV | F1 84.2 %, recall 73.5 % | Method yes |
| Pinheiro et al. 2023 [12] | Kosi, Bihar | Otsu on VV and VH + change detection | None found in the part we could read | Simplified version |
| Yadav et al. 2022 [5] | India chips of Sen1Floods11 | Attentive U-Net on radar | IoU 84 % | Way of averaging per country not stated |

Each study uses its own area and reference, so the numbers cannot be ranked. Overall accuracy is also easy to score highly on, because most pixels are dry.

## 3. The experiments

### A. Earlier methods, rebuilt (Section 16)

SMAGNet, SegFormer-B2, Prithvi-EO-2.0 300M and FCN-ResNet50 are trained on the same 252 hand-labelled chips as our model, with three seeds each. SMAGNet is also trained with all our input channels, and with our self-training labels, so that a difference can be traced to the design, the inputs or the labels.

First, a check: a U-Net, SegFormer and Prithvi are trained with the recipe of the optical papers (six raw bands, no synthetic cloud). **Outcome:** U-Net 86.2 (published 84.0), SegFormer 85.2 (83.4) and Prithvi 79.9 (82.2 to 83.1). Scores measured here must therefore not be ranked against published ones, and our Prithvi is weaker than the authors' own.

### B. Improvements (Section 17)

1. **Self-training:** our three version 2 models label the 4,160 weak chips again.
2. **Before-flood radar** from the same orbit, about 60 days earlier.
3. **Water history** from the JRC archive.

Models with inputs 2 and 3 get more information than the earlier methods. They are compared only with our own model without these inputs.

### C. C2S-MS Floods (Section 18)

- Ours and SMAGNet trained on 60 % of the chips and tested on 20 %, with the published cloud test. The authors' split is not published, so ours follows the same rule with a different random draw.
- **Real clouds:** models trained on Sen1Floods11 are tested on events that they have never seen, with labelled real clouds.
- **Training under real clouds:** half of every batch comes from C2S-MS chips with real clouds.
  - *Independent test:* trained on floods that Sen1Floods11 also contains, tested on 7 other floods (455 chips).
  - *India test:* trained on 577 chips of all floods except India, tested on the 68 Indian chips.
  - *Control:* the same chips, but the area under real cloud is left out of the training. Only a gain over this control shows that the clouds help. A gain over the older models could also come from the additional places or from the radar-based labels.
  - *Honest limit:* this experiment was added after we saw the weak Indian result under real cloud, so the paper must say that, and rest the claim on the independent test. Most of the water under cloud in that test lies in one Australian flood, so results are also given per flood.

### D. India (Section 19)

- All models are trained **without any Indian chip** and tested on all 68 hand-labelled chips of the Assam flood of 12 August 2016.
- The same flood is scored again with its **real monsoon clouds**, using the C2S-MS labels.
- The threshold methods of three Indian studies are applied to the same images.

**Final result.** Trained with real clouds from other floods, our model scores 57.6 ± 0.1 on the Indian chips with real monsoon clouds, against 48.0 for the NRSC-style rule. Only under the clouds it is 49.1 ± 0.4 against 48.0, which is level.

**Before that: the threshold methods on the hand labels.** Water IoU (%) against the hand labels:

| Method | All 68 Indian chips | The 14 official test chips |
|---|---:|---:|
| Otsu on VV (as in the Patna study) | 51.6 | 69.3 |
| Tile Otsu + height above drainage (as in NRSC/ISRO maps) | 54.2 | 71.0 |
| Otsu on VV and VH + change (as in the Kosi study, simplified) | 40.7 | 56.5 |
| *Our version 2, radar only* | *not a fair test: 40 of the 68 were training chips* | *70.6 ± 2.0* |
| *Our version 2, cross-attention, clear sky* | *not a fair test* | *91.3 ± 0.2* |

- On the 14 test chips, our **radar-only** network is no better than the simple NRSC-style rule. The large gain comes from adding optical data.
- The 14 test chips are easier than the full set of 68. This is why version 3 scores all 68 with models that never saw India.
- The hand labels were drawn with the help of clear optical images, so every radar method misses water that the labels contain.

## 4. Statistics

- Three seeds per model, except where a table says one.
- Paired bootstrap over test chips, 5,000 resamples, 95 % intervals.
- Holm correction for the number of comparisons in each table.
- A second interval that resamples whole flood events. It is wider, and it is the right one for claims about new places.
- Models, thresholds and the final variant are chosen on validation chips only.

## 5. What we can and cannot claim

| Claim | Verdict |
|---|---|
| Fusion beats radar alone and optical alone under partial cloud | **Supported** (three seeds) |
| Training on more floods, with their real clouds, makes the model work much better on new floods | **Supported**: +17.5 points under cloud. The clouds themselves explain 3.3 of them |
| It works better than Indian threshold rules on an Indian flood unseen in training | **Supported over the whole image** (+9.6), for **one** flood. Only under cloud it is level |
| Our model beats SMAGNet | **Only on Sen1Floods11 and India, and with its published, fewer inputs.** With equal inputs, or on its own dataset, the difference is not clear. Without real-cloud training, SMAGNet is better on the 7 unseen floods |
| Our model beats SegFormer and Prithvi | **Under cloud, yes.** In clear sky not for SegFormer, and not safe for Prithvi (our version scores below the published one) |
| Our model is best in clear sky | **No.** An optical U-Net is as good or slightly better |
| Self-training or before-flood radar helps | **Not shown** (three seeds, intervals include zero) |
| Cross-attention beats concatenation | **Not supported.** Do not claim it |

Our design ties with concatenation and is not clearly better than SMAGNet with equal inputs. The contribution of the paper is therefore the controlled comparison under synthetic and real cloud, the test on an Indian flood kept out of training, and the evidence that training data matters more than the fusion block.

## 6. The main gap: a second Indian flood

All Indian hand labels we could use come from **one event**. IndiaFloodBench [13] covers ten Indian floods, but nine of them have automatic labels. Its authors measured these labels against the hand labels in Assam and found that they miss about two thirds of the flooded pixels, so we do not use them as truth.

The strongest addition to the paper would be 25 to 30 chips from a second Indian flood, such as Bihar 2021, labelled by hand by two people on clear Sentinel-2 images. The agreement between the two people would also show how exact such labels can be.

## References

Values marked with [n] were read in that source. Check each one in the final published version before submission.

1. Li et al. 2023. Assessment of a new GeoAI foundation model for flood inundation mapping. [arXiv:2309.14500](https://arxiv.org/abs/2309.14500)
2. Szwarcman et al. 2024. Prithvi-EO-2.0. [arXiv:2412.02732](https://arxiv.org/abs/2412.02732)
3. Prithvi-CAFE. [arXiv:2601.02315](https://arxiv.org/abs/2601.02315)
4. Gherib et al. 2026. GL-FCR. Remote Sensing 18, 3674.
5. Yadav, Nascetti, Ban 2022. Deep attentive fusion network for flood detection on uni-temporal Sentinel-1 data. [Frontiers in Remote Sensing](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2022.1060144/pdf)
6. Ubaida et al. 2026. Integrating multi-source geospatial data and evaluating model architecture for flood inundation mapping. Remote Sensing 18, 3769.
7. Lee and Li 2026. SMAGNet. ISPRS Journal of Photogrammetry and Remote Sensing 232, 492–508. [arXiv:2601.00123](https://arxiv.org/abs/2601.00123), [code](https://github.com/ASUcicilab/SMAGNet)
8. Ghosh, Garg, Motagh, Martinis 2024. PFG. [PDF at DLR](https://elib.dlr.de/203307/1/Ghosh%20et%20al.%202024_PFG.pdf)
9. Near-real-time flood mapping using off-the-shelf models with SAR imagery and deep learning, 2021. [Remote Sensing 13, 2334](https://www.mdpi.com/2072-4292/13/12/2334)
10. Chimata et al. 2025. [NHESS 25, 2455–2472](https://nhess.copernicus.org/articles/25/2455/2025/)
11. Soudagar and Thakur 2025. [ISPRS Archives XLVIII-G-2025, 1367](https://isprs-archives.copernicus.org/articles/XLVIII-G-2025/1367/2025/isprs-archives-XLVIII-G-2025-1367-2025.pdf)
12. Pinheiro et al. 2023. Spatial Information Research. [doi:10.1007/s41324-023-00555-9](https://doi.org/10.1007/s41324-023-00555-9)
13. IndiaFloodBench. [GitHub](https://github.com/parth-sharma-10/IndiaFloodBench-GEE)
14. C2S-MS Floods, Cloud to Street and Microsoft, CC BY 4.0. [AWS Open Data](https://registry.opendata.aws/c2smsfloods/)
