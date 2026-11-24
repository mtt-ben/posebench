# Oral presentation — Wednesday 25 November 2026

> 10 min talk + 5 min questions. Slides as PDF on Moodle **before 9 am on 25 Nov**.
> English version of `docs/oral.md` (version 2, 19 Nov): **part 1 = the work and the initial hypotheses**
> (no results at all), **part 2 = analysis of the results, hypothesis by hypothesis**. All numbers come from
> `results/tables/` (full run of 11 Nov, 450 pairs per dataset, frozen config) and from the
> `c3vd_drift_check.csv` check of 19 Nov; re-check them if anything is re-run.
> Files for the slides: `results/slides_kit_en.zip`, everything in English (`python scripts/07_slides_kit.py --lang en`; French kit: `results/slides_kit.zip`).
> If `docs/oral.md` changes, update this file too.

## Storyline

1. **Part 1: what I did and what I expected.** State the question, formulate 4 hypotheses as
   **testable predictions** ("if H is true, we should see…"), then describe the setup used to test them.
   No results.
2. **Transition** (one sentence): "This is what I expected; let's see what the measurements say."
3. **Part 2: one slide per hypothesis**, with a clear verdict (confirmed / nuanced / not confirmed /
   not tested), then a summary.

Take-home message in one sentence:

> Deep matchers **keep their advantage** in endoscopy, SIFT loses twice as much; but what matters is
> **learning**, not being detector-free, and the accuracy of the ground truth limits what we can conclude
> among deep methods.

## The 4 initial hypotheses (present them as is in part 1)

They come from the project proposal (`docs/plan_projet.md`, section 2), rephrased as predictions.

| | Hypothesis | Why we believed it | Measurable prediction |
|---|---|---|---|
| **H1** | On natural photos, deep methods beat SIFT. | This is what the papers (SuperGlue, LoFTR, RoMa) show on similar datasets. | AUC@10 ETH3D: deep methods > SIFT, with a larger gap on hard pairs. |
| **H2** | In endoscopy, **all** methods degrade. | The networks have never seen a colon; the images have little texture, reflections, strong fisheye distortion. | Domain gap (AUC@10 C3VD − AUC@10 ETH3D) negative for all 4 methods. |
| **H3** | **Detector-free** methods (LoFTR, RoMa) degrade less than SIFT. *Related question: and less than SuperPoint+LightGlue, which still uses a detector?* | In a smooth area a detector finds few points, whereas a detector-free method can match everywhere. | Domain gap: LoFTR, RoMa < SIFT (in absolute value), and if the detector idea is right, LoFTR, RoMa < SP+LightGlue. |
| **H4** | Specular reflections and large motions remain hard **for everyone**. | A reflection moves with the camera (false point); a large motion changes the appearance a lot. | AUC drops as the difficulty level increases, for all methods; failures concentrated on reflections. |

## Slide plan (10 slides, ~9 min 40)

### Part 1 — The work and the hypotheses (~4 min 30)

| # | Title | Message | Visual | Time |
|---|---|---|---|---|
| 1 | Deep matchers and endoscopy: does the advantage survive the domain shift? | Topic and question in one sentence. | `example_eth3d_*.jpg` and `example_c3vd_*_raw.jpg` side by side | 0:20 |
| 2 | Why estimate the endoscope's motion? | Recovering the camera motion between two images is the basis of 3D reconstruction and navigation in the colon. Recent methods are trained on photos of streets and buildings. Do they work in a colon (little texture, reflections, fisheye)? | Raw C3VD image | 0:50 |
| 3 | Four initial hypotheses | The H1-H4 table above, short version: one line per hypothesis + "what we should see if it is true". Say explicitly: "I will check each of them in the second part." | Text (2-column table: hypothesis / prediction) | 1:10 |
| 4 | Method: four matchers, one pipeline | 4 methods from three families: hand-crafted detector (SIFT, 2004), learned detector (SuperPoint+LightGlue), detector-free (LoFTR semi-dense, RoMa dense). Published weights, no retraining. Everything else is identical: 1024 px images, at most 2048 matches, same RANSAC, same ground truth. Measure: rotation error and translation **direction** error, summarised by the **AUC@10°**; **domain gap** = AUC C3VD − AUC ETH3D. | `pipeline.png`; optionally 1 thumbnail `matches_roma_c3vd.png` to show what a "match" is | 1:10 |
| 5 | Data: two worlds, 450 pairs each | ETH3D: 12 scenes, DSLR camera, very accurate poses. C3VD: colonoscopy in a silicone phantom, 4 videos, measured poses. What I implemented: fisheye correction (Scaramuzza model), pose convention validated with depth, pairs selected from the **actual motion**, 3 difficulty levels (ETH3D: viewing angle; C3VD: distance travelled). | `pairs_histograms.png` + `c3vd_undistort_0035.png` | 1:00 |

**Transition (to say):** "So this is what I expected and how I measured it. Now let's see, hypothesis by
hypothesis, what the 3600 pose estimates tell us."

### Part 2 — Analysis of the results (~5 min 10)

| # | Title | Message and verdict | Visual | Time |
|---|---|---|---|---|
| 6 | H1 — On natural photos, deep methods dominate ✔ | **Confirmed.** AUC@10 ETH3D: RoMa 98.4, LoFTR 96.1, SP+LG 94.9, SIFT 84.3. On hard pairs SIFT loses 6 points (87.0 → 80.7), deep methods 1 to 3. Explain once how to read the curve: "for an error tolerance of x degrees, what fraction of pairs is correct?". Nuance: ETH3D is almost saturated for deep methods, so it barely separates them. | `auc_curves_eth3d.png` | 1:00 |
| 7 | H2 — In endoscopy, everyone degrades ✔ | **Confirmed.** AUC@10 C3VD: RoMa 74.0, LoFTR 71.6, SP+LG 67.2, SIFT 34.5. Domain gap from −24 to −50 points. Nuance: part of the deep methods' loss comes from the measurement itself (ground-truth noise ≈ 2° in translation direction, RoMa's median error is right at it; not drawn on the figure). | `auc_curves_c3vd.png` + `domain_gap.png` | 0:50 |
| 8 | H3 — Detector-free: better than SIFT, not better than SuperPoint+LightGlue ~ | **Confirmed against SIFT, not shown against SP+LG.** Domain gap: RoMa −24.4, LoFTR −24.5, SP+LG −27.7, SIFT −49.8. Among deep methods: only 3 points, and almost nothing without the suspicious video `trans_t2_c` (−18.8 / −18.5 / −19.2). SIFT stays far behind in every case (−39 at best). Conclusion: **learning** makes the difference, not the absence of a detector. | `domain_gap.png` then `c3vd_robustness.png` | 1:10 |
| 9 | H4 — Large motions and reflections: not what we expected ✘ / ? | **Large motions: not confirmed.** ETH3D: small drop (deep −1 to −3 points, SIFT −6). C3VD: the opposite, "easy" pairs (1-3 mm) are the worst (RoMa 61.8 / 77.9 / 82.7), because the ground-truth noise (≈ 0.36 mm) weighs heavily on a small displacement. Our "large" motions stay moderate (≤ 30°, ≤ 12 mm). **Reflections: not tested** (no analysis of specular areas). What the failures show: SIFT lacks matches (≈ 30 on its failed pairs); deep methods "fail" mostly where the ground truth drifts. | `auc_by_level.png` + 2-3 thumbnails from `c3vd_failures.png` (one per column) | 1:20 |
| 10 | Summary of hypotheses and limitations | Summary table (below). Limitations: phantom, not real tissue; 4 videos of a single colon; imperfect C3VD ground truth; ETH3D saturated; levels not comparable between datasets; no statistical test among deep methods. Next steps: C3VDv2 (more videos, debris), EndoSLAM (real tissue), reflection analysis. | Table | 0:50 |

If short on time: shorten slide 5 (keep only the histogram) and merge slides 6 and 7 (a single figure,
`auc_curves.png`).

### Summary table (slide 10)

| Hypothesis | Verdict | Main evidence |
|---|---|---|
| H1 Deep > SIFT on photos | ✔ confirmed | AUC@10 95-98 vs 84 |
| H2 Everyone degrades | ✔ confirmed | domain gap from −24 to −50 |
| H3 Detector-free degrades less | ✔ vs SIFT · ~ vs SP+LG | −24 vs −50; −24 vs −28 (−19 vs −19 without the suspicious video) |
| H4 Large motions, reflections are hard | ✘ motions · ? reflections | no clear drop with difficulty; reflections not measured |

### Tips for the figures

- One large figure per slide; say out loud what to look at ("the yellow curve is SIFT").
- Same colours everywhere: **RoMa blue, LoFTR orange, SP+LightGlue green, SIFT yellow**.
- Part 1: **no result numbers**. Match drawings can illustrate "what a match is", but without commenting
  on who wins.
- Each slide in part 2 starts with the hypothesis (one-line reminder) and ends with the verdict.
- Backup slides: `c3vd_error_vs_baseline.png` (for the question about easy pairs),
  `matches_*_eth3d.png`, `tables/final_table.tex`.

### Backup numbers

| | RoMa | LoFTR | SP+LightGlue | SIFT |
|---|---|---|---|---|
| AUC@10 ETH3D (easy / medium / hard) | 98.8 / 98.8 / 97.8 | 97.1 / 95.9 / 95.7 | 96.9 / 94.5 / 93.5 | 87.0 / 85.8 / 80.7 |
| AUC@10 ETH3D (all) | 98.4 | 96.1 | 94.9 | 84.3 |
| AUC@10 C3VD (easy / medium / hard) | 61.8 / 77.9 / 82.7 | 59.2 / 76.0 / 80.2 | 48.9 / 73.8 / 79.3 | 33.1 / 33.3 / 37.8 |
| AUC@10 C3VD (all) | 74.0 | 71.6 | 67.2 | 34.5 |
| Domain gap (all) | −24.4 | −24.5 | −27.7 | −49.8 |
| Domain gap without `trans_t2_c` | −18.8 | −18.5 | −19.2 | −39.1 |
| C3VD pairs above 10° | 15 | 15 | 33 | 209 |
| Median C3VD matches (inliers) | 2048 (1832) | 2048 (1392) | 259 (122) | 40 (15) |
| Time per pair (RTX 4060 Laptop) | 1.1 s | 0.4-0.6 s | 0.08-0.11 s | 0.12-0.17 s (CPU) |

C3VD ground-truth accuracy (compared with a pose computed using depth): 0.23° in rotation, 2.3° in
translation direction, 0.36 mm in position (medians). In `trans_t2_c` the discrepancy grows with the time
between the two images (~0.15 mm below 30 frames, ~0.63 mm beyond 100): probable drift, not proven.

## 10 likely questions from the jury

**1. C3VD is a silicone phantom: do your conclusions hold for a real patient?**
Not entirely, and that is the main limitation. The phantom was chosen because it provides an accurate
ground truth: without it, nothing can be measured. Real tissue adds mucus, deformation and more
reflections, so everything would probably be harder. The logical next step is EndoSLAM (pig organs) or the
"with debris" videos of C3VDv2.

**2. Is the C3VD ground truth accurate enough to rank the methods?**
To separate SIFT from the deep methods, yes. To separate RoMa from LoFTR, no. We measured it: about 2° of
error on the direction of motion, and RoMa is already at that level. In one video it also seems to drift
over time. We redid the computation without those pairs: the ranking does not change and SIFT still loses
twice as much. That is why we highlight AUC@10° rather than AUC@5°.

**3. RoMa is first everywhere: why say H3 is not shown?**
Because the gap with SuperPoint+LightGlue is small (3 points of domain gap) and it almost vanishes without
the suspicious video (−18.8 vs −19.2). With 4 videos of a single colon, I cannot claim such a fine
difference. I did not run a statistical test; a confidence interval obtained by resampling the pairs
(bootstrap) would be the right tool. The difference with SIFT, on the other hand, is 20 to 30 points and
shows up in every subset.

**4. Why AUC and not simply the mean error?**
A single completely failed pair (180°) is enough to blow up a mean. AUC answers a concrete question:
"what fraction of pairs is well estimated, and how well?". It is also the standard measure in the papers
(SuperGlue, LoFTR, LightGlue, RoMa), so our numbers are comparable to theirs.

**5. Why are the "easy" C3VD pairs handled worse than the "hard" ones?**
The level depends on the distance travelled (1-3 mm for "easy"). On a 1 mm displacement, a 0.36 mm
ground-truth error distorts the direction by almost 20°, whereas on 10 mm it hardly matters. So the
difficulty of the "easy" pairs comes mainly from the measurement, not from the methods
(figure `c3vd_error_vs_baseline.png`). This is also why H4 could not be confirmed on C3VD.

**6. Haven't the deep methods already seen ETH3D during training?**
LoFTR, LightGlue and RoMa are trained mainly on MegaDepth and ScanNet, not on ETH3D: that is precisely why
we did not use MegaDepth-1500. *To check in the papers before the talk* (and DINOv2, used by RoMa, is
pre-trained on a huge photo collection whose details are not known). Even if there were a bias, it would
concern ETH3D, and it would reduce the measured domain gap, not the opposite.

**7. Were the methods really treated the same way?**
Yes for everything we control: same images, same size, same cap of 2048 matches, same RANSAC, same ground
truth, settings frozen before the full runs. The only differences come from the official implementations:
RoMa works in colour, the others in greyscale; RoMa resizes the image internally. We kept them so as not to
"damage" any method. SIFT does not reach the match cap: that is its limitation, not a setting.

**8. Your hypothesis mentioned reflections: why not test them?**
It would have required detecting the reflection areas in each image (saturated pixels), then checking
whether the errors increase with the share of reflections. I did not do it for lack of time, and I prefer
to say "not tested" rather than conclude without measuring. In the failure gallery the main visible cause
is something else: lack of matches for SIFT, the ground truth for the others.

**9. Could one of these methods be used in real time during a colonoscopy?**
On a laptop GPU: SuperPoint+LightGlue processes a pair in 0.08 to 0.11 s (about 10 per second), with an
accuracy almost equal to RoMa's once the suspicious pairs are removed (75.7 vs 79.6). RoMa is the most
accurate but takes about 1 s per pair. Real time was not the goal here.

**10. How did you use AI in this project?**
The code was written with Claude Code (a programming assistant), following a plan I set. I made the
scientific decisions: datasets, pair criteria, metrics, settings. I checked each step with automated tests
(58 tests) and independent checks: synthetic scene, pose convention validated with depth, reproducibility.
*Check the course policy and adapt this sentence.*

### Bonus questions

- **Why only the direction of the translation?** With two images, you cannot tell 1 mm in front of a small
  object from 1 cm in front of an object ten times larger: only the direction is measurable.
- **Why not retrain the networks on endoscopy?** The question is precisely what they are worth as is;
  retraining is the natural next step but requires data with ground truth.
- **Why not ORB?** It is weaker than SIFT; SIFT is enough as the classical baseline.
- **Why are the levels not the same on both datasets?** You cannot have the same motions in a street and in
  a colon (ETH3D rotates 8 to 25°, C3VD moves forward with 2 to 6° of rotation): so the domain gap is
  computed over all pairs.

## To do before the 25th

- [ ] Check the training data of LoFTR, LightGlue and RoMa (question 6).
- [ ] Check the course policy on AI (question 10).
- [x] Pipeline diagram with the right settings: `pipeline.png` in `results/slides_kit_en.zip`.
- [ ] Make the slides from `results/slides_kit_en.zip` (see `README.txt` inside).
- [ ] Pick 2-3 thumbnails from `c3vd_failures.png` for slide 9.
- [ ] Rehearse out loud and time it (target: 9 min 30).
- [ ] Upload the PDF to Moodle before 9 am on 25 Nov.
