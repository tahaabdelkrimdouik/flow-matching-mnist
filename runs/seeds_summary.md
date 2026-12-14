# Seed study: OT model, training seeds 0, 1, 2

**Machine:** Apple M2 Pro (Mac14,9, 32 GB), macOS 26.1, PyTorch MPS backend.

**Software:** Python 3.13.13, torch 2.13.0, flow_matching 1.0.10, torchdiffeq 0.2.5.

**Code:** commit 782ddbc, with no local changes.

* train.py, study_steps.py and fmnist/ have not changed since the first commit a38d33e (8 Dec, 14:48): `git diff a38d33e 782ddbc` on those paths is empty.
* Seed 0 was trained before that commit (8 Dec, 01:31 to 02:32), so git cannot show the code it was trained with. Its config.json matches the current defaults.
* The edit log of the AI-assisted session that wrote the code shows two later changes to the training code (fmnist/flow.py and train.py, both last saved 8 Dec 13:09). Neither affects a new OT training run:
  * fmnist/flow.py gained an optional sampling time grid. Its default is the uniform grid used before.
  * train.py changed in two places. The `--resume` branch (re-seeding with seed + step, epoch counter) is skipped by a new run. Outside that branch, a new run now opens train_log.csv with "w" instead of "a", which gives the same file in a new, empty folder.
* study_steps.py was saved at 14:24, after the report's evaluation (13:31). The gate below shows that the current evaluation code gives exactly the report's seed-0 FIDs on all 15 shared settings.

**Training.** Seeds 1 and 2 were trained with:

```
train.py --scheduler cond_ot --seed {1,2} --out runs/fm_ot_seed{1,2}
```

The hyperparameters are the same as for seed 0 (runs/fm_ot/config.json: 12 000 iterations, batch 128, lr 2e-4, EMA 0.9995, base 32), and the training code is functionally the same (see **Code** above). Seed 0 is the existing main model: checkpoints/fm_ot.pt holds the EMA weights of runs/fm_ot/ckpt.pt.

**Evaluation.** Every model was evaluated with:

```
study_steps.py --methods euler midpoint --steps 1 2 4 8 10 16 25 32 50 64 100 --n 2000
```

* Noise seed 0 is used throughout, so every model and every N sees the same 2000 noise vectors.
* The Euler N = 10/25/50/100 rows are exactly what the planned Euler-only command would give. Midpoint and the other N values were added to test the report's "midpoint with 8 steps" across trainings.
* err_ref is the RMSE to RK4 with 512 steps on the first 500 samples. This is not the README table's reference (RK4 with 128 steps on 200 samples).
* ms_per_sample is ignored, because the timing results come from the other computer.

**Extra runs.** runs/fm_ot_seed0_noise{1,2} evaluate the seed-0 model with noise seeds 1 and 2. They measure sampling noise only.

**Automatic gate.** Before any training, the seed-0 model was re-evaluated and compared with:
* runs/fm_ot/steps_study (same machine; FID expected to be identical);
* steps_10_25_50_100 (CPU run; Euler FID must be within 1 point, as the task requires).

The chain stops before training if either check fails.

## Protocol (written before any new result)

* Inside one run every setting uses the same noise, so the gaps between settings are paired:
  * E50 − E100: seed 0 with the CPU numbers gives +1.43.
  * E25 − E50: +3.75.
  * M8 − E50 (midpoint 8 steps = 16 NFE): +0.03.
  * M16 − E100: −0.10.
  * Each setting minus the same run's dopri5.
* For every gap we report all values, the mean, the sample sd (n − 1) and the sign count. Three runs give only 2 degrees of freedom, so the sd is rough. No p-values.
* "Consistent" means the same sign in every run. "About equal" means the sign changes across runs, or the gap is smaller than the spread across noise draws.
* The planned question is also answered literally: E50 − E100 compared with the sd of FID(E50) across seeds.
* The training spread (3 models, same noise) and the sampling spread (1 model, 3 noise draws) are reported separately and never pooled.
* Every run is reported. No seed is dropped or chosen.
* Final loss = mean of the last 10 rows of train_log.csv (seed 0: 0.1725).
* Any `--resume` or interruption is reported.

## Run log

* The whole chain ran on 13 Dec 2026 from 01:44 to 05:24, without interruption:
  * 01:44 to 02:03: seed-0 evaluation and gate.
  * Seed 1: training 02:03 to 03:05, evaluation 03:05 to 03:24.
  * Seed 2: training 03:24 to 04:26, evaluation 04:26 to 04:45.
  * 04:45 to 05:24: the two noise draws.
* Nothing failed and no run was resumed (no repeated steps in any train_log.csv).
* **Gate passed.**
  * The seed-0 model re-evaluated on this Mac gave exactly the report's FIDs: all 15 shared settings are identical, with the same dopri5 NFE (188).
  * Its Euler 10/25/50/100 FIDs match the CPU run (steps_10_25_50_100) to 4 decimals.
* **Training.**
  * Each training took 61 to 62 minutes.
  * Final loss: 0.1725 / 0.1727 / 0.1729 (seeds 0 / 1 / 2).
  * The config.json files of seeds 1 and 2 differ from seed 0's only in `seed` and `out`.
* The noise-draw folders (runs/fm_ot_seed0_noise1 and runs/fm_ot_seed0_noise2) were not in the study plan's list of paths to commit. They are in a second commit on this branch, so that the numbers quoted in Answer 4 and in the likely questions can be checked. Their numbers are also in the tables below.

## Answers

Notation:
* All values are FID (lower is better), computed on 2000 generated images. E50 is Euler with 50 steps; M8 is midpoint with 8 steps (16 network evaluations).
* **Trainings** are seeds 0, 1 and 2, all evaluated on the same 2000 noise vectors (noise seed 0).
* **Noise draws** are the seed-0 model evaluated on three different sets of 2000 noise vectors (noise seeds 0, 1 and 2; noise 0 is the same run as seed 0).
* sd is the sample standard deviation (n − 1) over 3 values, so it is rough. There are no p-values. The training spread and the noise spread are reported separately.

**1. Is the trend the same in every training? Yes.**
* In all three trainings, FID drops steeply up to about 25 Euler steps and then levels off. Euler 10 → 25 → 50 → 100:
  * Seed 0: 50.30 → 28.56 → 24.82 → 23.38.
  * Seed 1: 44.30 → 23.73 → 20.05 → 18.60.
  * Seed 2: 52.76 → 28.96 → 23.85 → 22.14.
* The paired gaps have the same sign in every training:
  * Going from 25 to 50 steps gains +3.75 / +3.69 / +5.11.
  * Going from 50 to 100 gains +1.43 / +1.45 / +1.70.
  * Euler with 100 steps is still worse than dopri5 in every training: +0.83 / +1.10 / +1.42.
* The same signs hold on the two extra noise draws of the seed-0 model:
  * 25 → 50: +5.15, +4.86.
  * 50 → 100: +2.13, +2.08.
  * Euler 100 − dopri5: +1.24, +1.19.
* At an equal number of network evaluations, midpoint gave a lower FID than Euler in all five runs, at every budget from 2 to 100 evaluations (40 of 40 pairs).
  * For example, at 16 evaluations, midpoint with 8 steps was 8.0 to 10.6 points below Euler with 16.
  * This comparison is not in the protocol's list of gaps. It is read directly from the FID tables.
  * It confirms the report's "At equal cost, midpoint is the best choice for few steps" (§4.2) against Euler. RK4 was not re-run.

**2. Is the 50 → 100 gain bigger than the spread between seeds?**
* Literally, no. The gain (mean +1.53) is smaller than the spread of the Euler-50 FID across trainings (sd 2.52, range 4.77).
* Paired, the gain is consistent:
  * Inside each training, 100 steps beat 50 steps (3/3), by 1.43 to 1.70 points.
  * The spread of the gain across trainings (sd 0.15) is much smaller than the gain itself.
* So the 50 → 100 gain is real inside every model. But it is small: about a third of the 25 → 50 gain (mean +4.18), for twice the cost.

**3. Does midpoint with 8 steps still match Euler with 50 in every training? Only approximately: it was slightly worse in every run.**
* M8 − E50 = +0.03 / +1.46 / +1.23 across the trainings, and +2.08 / +0.98 on the extra noise draws. The report's +0.03 is the most favourable of the five.
* Under the protocol both labels apply, and they disagree. The protocol does not say which rule wins, so we give both:
  * The sign is consistent (5/5 > 0): midpoint 8 was worse in every run, by +0.03 to +2.08 (about +1 on average).
  * The mean gap (+0.91 across trainings, sd 0.77; +1.03 across noise draws) is no bigger than its spread across noise draws (sd 1.03). The protocol calls that "about equal".
* Planned in the protocol: midpoint with 16 steps (32 evaluations) was at least as good as Euler with 100 in every run, with about 3 times fewer evaluations. The sign is consistent (0/5 > 0):
  * M16 − E100 = −0.10 / −0.05 / −0.66 across the trainings.
  * −0.01 / −0.11 on the extra noise draws.
* *Post hoc (not in the protocol):* midpoint with 10 steps (20 evaluations) vs Euler with 50. We looked at it after seeing the M8 result in the trainings. The two noise draws finished after that choice, so they test it on noise not seen when choosing. But they only cover the seed-0 model: they measure sampling noise, not other trainings.
  * M10 − E50 = −0.35 / −0.08 / −0.49 across the trainings, and −0.01 / −0.82 on the noise draws.
  * Midpoint 10 was never worse. But the gap is within its noise-draw spread (sd 0.41), so the two are about equal, with 2.5 times fewer evaluations.

**4. How does the noise spread compare with the training spread? About the same size near convergence; with few steps the training spread was larger.**
* **With few steps,** the training spread was larger, although sds over 3 values are rough. Training sd vs noise sd:
  * Euler 10: 4.35 vs 2.55.
  * Euler 16: 3.27 vs 1.52.
  * Euler 25: 2.91 vs 2.12.
  * Midpoint 4: 2.65 vs 1.22.
* **Near convergence,** changing only the noise moves the seed-0 model's FID about as much as changing the training seed. This holds from 50 Euler steps (10 midpoint steps) on, and for dopri5 (training/noise sd ratio 0.77 to 0.93):

  | FID | training sd (range) | noise sd (range) |
  |---|---|---|
  | Euler 50 | 2.52 (4.77) | 2.73 (5.36) |
  | Euler 100 | 2.48 (4.78) | 3.05 (6.06) |
  | dopri5 | 2.55 (5.04) | 3.24 (6.46) |

* So with 2000 images, one FID value at these settings is uncertain by roughly ±3 points (one sd). Two noise draws of the same model differed by up to 6.5 points.
* **The three trainings differ by about 5 points** (Euler 50 range 4.77, dopri5 5.04).
  * Changing only the noise moves one model's FID by at least as much (Euler 50, Euler 100 and dopri5: range 5.4 to 6.5, sd 2.7 to 3.2).
  * But that is not the right yardstick here. All three trainings were evaluated on the same 2000 noise vectors, and the sample grids show that they turn them into mostly the same digits. So part of that noise is likely shared and cancels in their differences.
  * How much cancels was not measured, because only the seed-0 model was evaluated on more than one noise draw. More runs of the same two kinds would not measure it either.
  * So this study does not rank the trainings, but it does not show that their differences are sampling noise either. Evaluating seeds 1 and 2 on noise seeds 1 and 2 would measure it.
* **Paired gaps between nearby settings are much more stable than single FID values.**
  * E50 − E100 has sd 0.15 across trainings and 0.39 across noise draws, against 2.52 and 2.73 for FID(E50) alone.
  * Pairing helps less for M8 − E50: noise-draw sd 1.03, against 1.72 for FID(M8) alone.
  * Gaps between distant settings can be less stable than a single FID. Midpoint 4 − dopri5 has noise-draw sd 2.04, against 1.22 for FID(M4) alone; its training sd is 1.27, against 2.65.
  * That is why every answer above compares nearby settings inside the same run.

## For the oral (plain words)

English:
1. We trained the same model two more times with different random seeds and the same settings, and redid the step study on all three.
2. The effect of the number of steps is the same every time: large gains up to 25 to 50 Euler steps, then only small gains for twice the cost.
3. We also redrew the 2000 starting noises of the original model twice.
   * For 50 Euler steps or more, and for dopri5, this moved one FID value by about 3 points (one standard deviation; up to 6.5 points between two draws). That is as much as retraining did.
   * So we compare step counts on the same noise, and we do not rank the trainings.
4. (Optional) If the solver can be chosen:
   * Midpoint calls the network twice per step, and at an equal number of calls it beat Euler in all five runs.
   * Midpoint with 8 steps (16 calls) was close to Euler with 50 but slightly worse in every run, by 0.03 to 2.1 points. The report's run had the smallest gap (24.84 vs 24.82), the most favourable of the five.
   * Midpoint with 10 steps (20 calls) was about as good as Euler with 50 in all five runs, with 2.5 times fewer calls. We chose to look at it after seeing the 8-step result, and the two noise redraws that finished afterwards agree.

Français :
1. Nous avons entraîné le même modèle deux fois de plus avec des graines aléatoires différentes et les mêmes réglages, et refait l'étude du nombre de pas sur les trois.
2. L'effet du nombre de pas est le même à chaque fois : de gros gains tant qu'on reste sous 25 à 50 pas d'Euler, puis seulement de petits gains pour un coût double.
3. Nous avons aussi refait deux tirages des 2 000 bruits de départ pour le modèle d'origine.
   * Pour 50 pas d'Euler ou plus, et pour dopri5, cela a fait varier une valeur de FID d'environ 3 points (un écart-type ; jusqu'à 6,5 points entre deux tirages). C'est autant qu'un nouvel entraînement.
   * Nous comparons donc les nombres de pas avec le même bruit, et nous ne classons pas les entraînements.
4. (Facultatif) Si l'on peut choisir le solveur :
   * Le point milieu appelle le réseau deux fois par pas, et à nombre d'appels égal il a battu Euler dans les cinq essais.
   * Le point milieu à 8 pas (16 appels) est resté proche d'Euler à 50 pas, mais un peu moins bon à chaque fois, de 0,03 à 2,1 points. L'essai du rapport avait le plus petit écart (24,84 contre 24,82), le cas le plus favorable des cinq.
   * Le point milieu à 10 pas (20 appels) a fait à peu près aussi bien qu'Euler à 50 pas dans les cinq essais, avec 2,5 fois moins d'appels. Nous avons choisi de le regarder après avoir vu le résultat à 8 pas, et les deux tirages de bruit terminés ensuite vont dans le même sens.

### Likely questions

**Q1. If one FID is only good to about 3 points, how can a 1.4 to 2.1-point gain from 50 to 100 steps be real?**
* Both step counts start from the same 2000 noise images, so a lucky or unlucky draw moves both FIDs together. One of the two redraws (noise seed 1) moved Euler 50 by −5.36 and Euler 100 by −6.06.
* The difference cancels most of that: 100 steps beat 50 steps in all five runs (by 1.43 to 2.13), with a spread of only 0.15 across trainings and 0.39 across noise draws.

**Q2. Does the report's "midpoint with 8 steps" still hold?**
* Partly. It stays close to Euler with 50 but was slightly worse in all five runs (by 0.03 to 2.08 points).
* Its FID was 2.3 to 5.5 points above dopri5; the report's 2.3 was the best of the five.
* What we planned, and what holds in all five runs: midpoint with 16 steps (32 calls) is at least as good as Euler with 100 (100 calls).

**Q3. Why not compute FID on more images?**
* For the step-count question, the paired differences are already precise (Euler 50 − 100: sd 0.15 across trainings, 0.39 across noise draws).
* One evaluation of the 23 settings already takes about 19 minutes per model on the M2 with 2000 images, and the sampling part grows in proportion to the number of images.
* More images would mainly sharpen the absolute FIDs and the comparison between trainings.
* For scale: from 50 Euler steps (10 midpoint steps) on, and for dopri5, our FIDs are 16 to 25, and 2000 real training images score 7.84 against the test set.

**Q1. Si une FID n'est fiable qu'à environ 3 points près, comment un gain de 1,4 à 2,1 points entre 50 et 100 pas peut-il être réel ?**
* Les deux nombres de pas partent des mêmes 2 000 images de bruit, donc un tirage favorable ou défavorable déplace les deux FID ensemble. L'un des deux nouveaux tirages (graine de bruit 1) a fait varier Euler 50 de −5,36 et Euler 100 de −6,06.
* La différence en élimine l'essentiel : 100 pas ont battu 50 pas dans les cinq essais (de 1,43 à 2,13 points), avec un écart-type de seulement 0,15 entre entraînements et de 0,39 entre tirages de bruit.

**Q2. La recommandation du rapport, le point milieu à 8 pas, tient-elle toujours ?**
* En partie. Il reste proche d'Euler à 50 pas, mais il a été un peu moins bon dans les cinq essais (de 0,03 à 2,08 points).
* Sa FID a dépassé celle de dopri5 de 2,3 à 5,5 points ; les 2,3 points du rapport étaient le meilleur des cinq cas.
* Ce qui était prévu et tient dans les cinq essais : le point milieu à 16 pas (32 appels) fait au moins aussi bien qu'Euler à 100 pas (100 appels).

**Q3. Pourquoi ne pas calculer la FID sur plus d'images ?**
* Pour la question du nombre de pas, les différences appariées sont déjà précises (Euler 50 − 100 : écart-type 0,15 entre entraînements, 0,39 entre tirages de bruit).
* Une évaluation des 23 réglages prend déjà environ 19 minutes par modèle sur le M2 avec 2 000 images, et la durée de l'échantillonnage croît proportionnellement au nombre d'images.
* Plus d'images serviraient surtout à préciser les FID absolues et la comparaison entre entraînements.
* Pour donner un ordre de grandeur : à partir de 50 pas d'Euler (10 pas de point milieu), et pour dopri5, nos FID vont de 16 à 25, et 2 000 images réelles d'entraînement obtiennent 7,84 face au jeu de test.

## Notes for the report

These are suggestions only. REPORT.* and RAPPORT.* were not edited. RK4 and the non-uniform time grids were not re-run, so nothing here checks the report's RK4 or time-grid numbers (for example §5.2's 32.3 for midpoint with 4 steps on the t = 0-refined grid).

**Out of date if the seed study goes into the report:**
* §5.3 (REPORT.md l.356, RAPPORT.md l.358), "we used a single training seed per path": the OT path now has three training seeds (the VP path still has one).

**Holds in all five runs:**
* "25 to 50 Euler steps is the best compromise" (README).
* §4.2, "At equal cost, midpoint is the best choice for few steps", against Euler only: midpoint beat Euler at every equal budget. The comparison with RK4 was not re-run.
* §4.2, "From 32 NFE for midpoint ... it stays within 1.3 points of the dopri5 value": midpoint 16 − dopri5 was at most +1.22.
* §5.2 (REPORT.md l.351, RAPPORT.md l.353), "If quality must match the adaptive solver, 32 NFE of midpoint ... are enough", if "match" means within the 1.3 points §4.2 uses.
  * Midpoint 16 − dopri5 was +0.73 in the report's run and +0.76 to +1.22 in the other four (noise-draw sd 0.25).
  * Midpoint 16 stays about 1 point behind dopri5 in every run, so "comes within about 1 point of the adaptive solver" is safer than "match".

**Holds only in the report's run:**
* §4.2, "... and from 64 NFE for every solver": Euler at 64 NFE was within 1.3 points of dopri5 only in the report's run (+1.24). It was 1.85 to 2.48 points above in the other four.
* §5.2 (REPORT.md l.351, RAPPORT.md l.353), "within 2.3 points of the adaptive solver": the report's run happened to give the smallest midpoint-8 gap of the five runs. Midpoint 8 − dopri5 was +2.29 there, but +4.01 / +4.36 for seeds 1 / 2 and +5.45 / +4.25 for noise draws 1 / 2.

**Rounding (not from this study):** the report and README give the seed-0 dopri5 FID as 22.6 (e.g. REPORT.md l.222, README.md l.53). The raw value is 22.549, which rounds to 22.5.

**What to write about midpoint 8 vs Euler 50:**
* Do not add a sentence saying that midpoint with 8 steps reaches the same FID as Euler with 50. The README shows both at 24.8, in two different tables.
* Midpoint 8 was worse than Euler 50 in all five runs (+0.03 to +2.08). Its mean gap (+0.91 across trainings, +1.03 across noise draws) is no bigger than the gap's noise-draw sd (1.03), so write "about as good as Euler with 50, slightly worse in every run".

**Other midpoint results:**
* Planned in the protocol: midpoint with 16 steps (32 evaluations) was at least as good as Euler with 100 in all five runs (M16 − E100 from −0.66 to −0.01).
* Post hoc (chosen after seeing the M8 result, not in the protocol): midpoint with 10 steps (20 evaluations) was about as good as Euler with 50 in all five runs (M10 − E50 from −0.82 to −0.01). Present it as a lead to confirm, not as a tested result.

**How precise FID is:**
* From 50 Euler steps (10 midpoint steps) on, and for dopri5, FID values computed on 2000 images vary by about 3 points. That is one standard deviation over three noise draws; two draws differed by up to 6.5 points.
* Comparisons between nearby settings on the same noise are much more precise: Euler 50 vs 100 has sd 0.15 across trainings and 0.39 across noise draws.
* Between distant settings, pairing helps less. Euler 10 − dopri5 has sd 2.79 across trainings and 1.27 across noise draws; midpoint 4 − dopri5 has 1.27 and 2.04.

## Results

The tables below are generated from each run's results.json:
* Seed 0, 1 and 2 use noise seed 0.
* Noise 0, 1 and 2 are the seed-0 model with noise seeds 0, 1 and 2. Noise 0 is the same run as seed 0.
* The NFE column lists the value for each run, in column order.

### FID per training seed (noise seed 0 for every model)

| setting | NFE | seed 0 | seed 1 | seed 2 | mean | sd (n-1) |
|---|---|---|---|---|---|---|
| dopri5 adaptive | 188/182/188 | 22.55 | 17.51 | 20.72 | 20.26 | 2.55 |
| euler 1 | 1/1/1 | 5665.99 | 5386.14 | 5595.08 | 5549.07 | 145.49 |
| euler 2 | 2/2/2 | 1330.03 | 1287.08 | 1330.00 | 1315.70 | 24.79 |
| euler 4 | 4/4/4 | 196.95 | 183.21 | 208.14 | 196.10 | 12.49 |
| euler 8 | 8/8/8 | 66.28 | 58.06 | 68.03 | 64.12 | 5.32 |
| euler 10 | 10/10/10 | 50.30 | 44.30 | 52.76 | 49.12 | 4.35 |
| euler 16 | 16/16/16 | 34.54 | 29.50 | 35.64 | 33.23 | 3.27 |
| euler 25 | 25/25/25 | 28.56 | 23.73 | 28.96 | 27.08 | 2.91 |
| euler 32 | 32/32/32 | 26.66 | 22.19 | 26.68 | 25.18 | 2.58 |
| euler 50 | 50/50/50 | 24.82 | 20.05 | 23.85 | 22.90 | 2.52 |
| euler 64 | 64/64/64 | 23.79 | 19.36 | 23.14 | 22.09 | 2.39 |
| euler 100 | 100/100/100 | 23.38 | 18.60 | 22.14 | 21.38 | 2.48 |
| midpoint 1 | 2/2/2 | 645.14 | 684.67 | 648.25 | 659.35 | 21.98 |
| midpoint 2 | 4/4/4 | 94.92 | 94.63 | 105.33 | 98.29 | 6.10 |
| midpoint 4 | 8/8/8 | 37.33 | 33.11 | 38.00 | 36.15 | 2.65 |
| midpoint 8 | 16/16/16 | 24.84 | 21.51 | 25.08 | 23.81 | 1.99 |
| midpoint 10 | 20/20/20 | 24.46 | 19.97 | 23.35 | 22.59 | 2.34 |
| midpoint 16 | 32/32/32 | 23.28 | 18.56 | 21.48 | 21.10 | 2.38 |
| midpoint 25 | 50/50/50 | 22.75 | 17.82 | 21.34 | 20.64 | 2.54 |
| midpoint 32 | 64/64/64 | 22.70 | 17.60 | 21.04 | 20.45 | 2.60 |
| midpoint 50 | 100/100/100 | 22.33 | 17.56 | 20.43 | 20.11 | 2.40 |
| midpoint 64 | 128/128/128 | 22.58 | 17.63 | 20.73 | 20.31 | 2.50 |
| midpoint 100 | 200/200/200 | 22.53 | 17.61 | 20.68 | 20.27 | 2.49 |

### IS per training seed

| setting | NFE | seed 0 | seed 1 | seed 2 | mean | sd (n-1) |
|---|---|---|---|---|---|---|
| dopri5 adaptive | 188/182/188 | 9.276 | 9.388 | 9.315 | 9.326 | 0.057 |
| euler 1 | 1/1/1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| euler 2 | 2/2/2 | 2.070 | 2.314 | 2.108 | 2.164 | 0.131 |
| euler 4 | 4/4/4 | 7.654 | 7.756 | 7.577 | 7.662 | 0.090 |
| euler 8 | 8/8/8 | 8.786 | 8.858 | 8.705 | 8.783 | 0.076 |
| euler 10 | 10/10/10 | 8.916 | 8.993 | 8.860 | 8.923 | 0.067 |
| euler 16 | 16/16/16 | 9.096 | 9.167 | 9.078 | 9.114 | 0.047 |
| euler 25 | 25/25/25 | 9.168 | 9.272 | 9.172 | 9.204 | 0.059 |
| euler 32 | 32/32/32 | 9.206 | 9.298 | 9.202 | 9.235 | 0.055 |
| euler 50 | 50/50/50 | 9.256 | 9.327 | 9.267 | 9.283 | 0.038 |
| euler 64 | 64/64/64 | 9.249 | 9.327 | 9.280 | 9.285 | 0.039 |
| euler 100 | 100/100/100 | 9.246 | 9.349 | 9.293 | 9.296 | 0.051 |
| midpoint 1 | 2/2/2 | 4.627 | 4.600 | 4.562 | 4.596 | 0.032 |
| midpoint 2 | 4/4/4 | 8.411 | 8.282 | 8.284 | 8.326 | 0.074 |
| midpoint 4 | 8/8/8 | 9.021 | 9.078 | 8.968 | 9.022 | 0.055 |
| midpoint 8 | 16/16/16 | 9.198 | 9.304 | 9.219 | 9.240 | 0.056 |
| midpoint 10 | 20/20/20 | 9.231 | 9.309 | 9.256 | 9.265 | 0.040 |
| midpoint 16 | 32/32/32 | 9.253 | 9.346 | 9.290 | 9.296 | 0.046 |
| midpoint 25 | 50/50/50 | 9.260 | 9.375 | 9.290 | 9.308 | 0.059 |
| midpoint 32 | 64/64/64 | 9.271 | 9.390 | 9.308 | 9.323 | 0.061 |
| midpoint 50 | 100/100/100 | 9.281 | 9.386 | 9.319 | 9.329 | 0.053 |
| midpoint 64 | 128/128/128 | 9.265 | 9.384 | 9.305 | 9.318 | 0.060 |
| midpoint 100 | 200/200/200 | 9.266 | 9.385 | 9.301 | 9.317 | 0.061 |

### err_ref per training seed (RMSE to RK4-512, first 500 samples)

| setting | NFE | seed 0 | seed 1 | seed 2 | mean | sd (n-1) |
|---|---|---|---|---|---|---|
| dopri5 adaptive | 188/182/188 | 0.0224 | 0.0223 | 0.0230 | 0.0226 | 0.0004 |
| euler 1 | 1/1/1 | 0.4959 | 0.5011 | 0.5039 | 0.5003 | 0.0041 |
| euler 2 | 2/2/2 | 0.4053 | 0.4086 | 0.4144 | 0.4094 | 0.0046 |
| euler 4 | 4/4/4 | 0.2800 | 0.2831 | 0.2899 | 0.2844 | 0.0051 |
| euler 8 | 8/8/8 | 0.1912 | 0.1950 | 0.1990 | 0.1951 | 0.0039 |
| euler 10 | 10/10/10 | 0.1619 | 0.1705 | 0.1746 | 0.1690 | 0.0065 |
| euler 16 | 16/16/16 | 0.1259 | 0.1380 | 0.1386 | 0.1342 | 0.0072 |
| euler 25 | 25/25/25 | 0.0962 | 0.1036 | 0.1022 | 0.1007 | 0.0039 |
| euler 32 | 32/32/32 | 0.0838 | 0.0917 | 0.0892 | 0.0882 | 0.0040 |
| euler 50 | 50/50/50 | 0.0607 | 0.0654 | 0.0657 | 0.0640 | 0.0028 |
| euler 64 | 64/64/64 | 0.0510 | 0.0589 | 0.0585 | 0.0561 | 0.0044 |
| euler 100 | 100/100/100 | 0.0348 | 0.0476 | 0.0431 | 0.0419 | 0.0065 |
| midpoint 1 | 2/2/2 | 0.5107 | 0.5196 | 0.5264 | 0.5189 | 0.0079 |
| midpoint 2 | 4/4/4 | 0.2506 | 0.2559 | 0.2626 | 0.2564 | 0.0060 |
| midpoint 4 | 8/8/8 | 0.1320 | 0.1361 | 0.1349 | 0.1343 | 0.0021 |
| midpoint 8 | 16/16/16 | 0.0807 | 0.0841 | 0.0819 | 0.0822 | 0.0017 |
| midpoint 10 | 20/20/20 | 0.0619 | 0.0705 | 0.0650 | 0.0658 | 0.0044 |
| midpoint 16 | 32/32/32 | 0.0351 | 0.0457 | 0.0419 | 0.0409 | 0.0054 |
| midpoint 25 | 50/50/50 | 0.0128 | 0.0195 | 0.0309 | 0.0211 | 0.0092 |
| midpoint 32 | 64/64/64 | 0.0122 | 0.0243 | 0.0186 | 0.0184 | 0.0060 |
| midpoint 50 | 100/100/100 | 0.0446 | 0.0168 | 0.0155 | 0.0257 | 0.0164 |
| midpoint 64 | 128/128/128 | 0.0147 | 0.0046 | 0.0055 | 0.0083 | 0.0056 |
| midpoint 100 | 200/200/200 | 0.0155 | 0.0040 | 0.0030 | 0.0075 | 0.0069 |

### Paired FID gaps per training seed

| FID gap (paired) | seed 0 | seed 1 | seed 2 | mean | sd (n-1) | sign |
|---|---|---|---|---|---|---|
| E25 - E50 | +3.75 | +3.69 | +5.11 | +4.18 | 0.80 | 3/3 > 0 |
| E50 - E100 | +1.43 | +1.45 | +1.70 | +1.53 | 0.15 | 3/3 > 0 |
| M8 - E50 | +0.03 | +1.46 | +1.23 | +0.91 | 0.77 | 3/3 > 0 |
| M16 - E100 | -0.10 | -0.05 | -0.66 | -0.27 | 0.34 | 0/3 > 0 |
| M10 - E50 (post hoc) | -0.35 | -0.08 | -0.49 | -0.31 | 0.21 | 0/3 > 0 |
| euler 10 - dopri5 | +27.75 | +26.79 | +32.04 | +28.86 | 2.79 | 3/3 > 0 |
| euler 25 - dopri5 | +6.01 | +6.23 | +8.24 | +6.83 | 1.23 | 3/3 > 0 |
| euler 50 - dopri5 | +2.27 | +2.54 | +3.13 | +2.65 | 0.44 | 3/3 > 0 |
| euler 100 - dopri5 | +0.83 | +1.10 | +1.42 | +1.12 | 0.29 | 3/3 > 0 |
| midpoint 4 - dopri5 | +14.78 | +15.61 | +17.28 | +15.89 | 1.27 | 3/3 > 0 |
| midpoint 8 - dopri5 | +2.29 | +4.01 | +4.36 | +3.55 | 1.11 | 3/3 > 0 |
| midpoint 16 - dopri5 | +0.73 | +1.05 | +0.76 | +0.85 | 0.18 | 3/3 > 0 |

### FID of the seed-0 model on different noise draws (sampling noise only)

| setting | NFE | noise 0 | noise 1 | noise 2 | mean | sd (n-1) |
|---|---|---|---|---|---|---|
| dopri5 adaptive | 188/182/188 | 22.55 | 16.09 | 19.75 | 19.46 | 3.24 |
| euler 1 | 1/1/1 | 5665.99 | 5666.36 | 5669.44 | 5667.27 | 1.89 |
| euler 2 | 2/2/2 | 1330.03 | 1304.99 | 1330.39 | 1321.80 | 14.57 |
| euler 4 | 4/4/4 | 196.95 | 188.53 | 198.03 | 194.50 | 5.20 |
| euler 8 | 8/8/8 | 66.28 | 60.76 | 67.04 | 64.69 | 3.43 |
| euler 10 | 10/10/10 | 50.30 | 45.71 | 49.92 | 48.64 | 2.55 |
| euler 16 | 16/16/16 | 34.54 | 31.84 | 34.40 | 33.59 | 1.52 |
| euler 25 | 25/25/25 | 28.56 | 24.60 | 27.88 | 27.02 | 2.12 |
| euler 32 | 32/32/32 | 26.66 | 22.73 | 25.28 | 24.89 | 2.00 |
| euler 50 | 50/50/50 | 24.82 | 19.46 | 23.03 | 22.43 | 2.73 |
| euler 64 | 64/64/64 | 23.79 | 18.57 | 22.15 | 21.50 | 2.67 |
| euler 100 | 100/100/100 | 23.38 | 17.33 | 20.94 | 20.55 | 3.05 |
| midpoint 1 | 2/2/2 | 645.14 | 640.69 | 637.41 | 641.08 | 3.88 |
| midpoint 2 | 4/4/4 | 94.92 | 94.03 | 91.20 | 93.38 | 1.94 |
| midpoint 4 | 8/8/8 | 37.33 | 34.94 | 36.53 | 36.26 | 1.22 |
| midpoint 8 | 16/16/16 | 24.84 | 21.54 | 24.00 | 23.46 | 1.72 |
| midpoint 10 | 20/20/20 | 24.46 | 19.44 | 22.21 | 22.04 | 2.51 |
| midpoint 16 | 32/32/32 | 23.28 | 17.31 | 20.83 | 20.47 | 3.00 |
| midpoint 25 | 50/50/50 | 22.75 | 16.54 | 20.09 | 19.79 | 3.11 |
| midpoint 32 | 64/64/64 | 22.70 | 16.48 | 20.19 | 19.79 | 3.13 |
| midpoint 50 | 100/100/100 | 22.33 | 16.10 | 19.64 | 19.36 | 3.12 |
| midpoint 64 | 128/128/128 | 22.58 | 16.08 | 19.92 | 19.53 | 3.27 |
| midpoint 100 | 200/200/200 | 22.53 | 16.14 | 19.83 | 19.50 | 3.21 |

### Paired FID gaps per noise draw (seed-0 model)

| FID gap (paired) | noise 0 | noise 1 | noise 2 | mean | sd (n-1) | sign |
|---|---|---|---|---|---|---|
| E25 - E50 | +3.75 | +5.15 | +4.86 | +4.58 | 0.74 | 3/3 > 0 |
| E50 - E100 | +1.43 | +2.13 | +2.08 | +1.88 | 0.39 | 3/3 > 0 |
| M8 - E50 | +0.03 | +2.08 | +0.98 | +1.03 | 1.03 | 3/3 > 0 |
| M16 - E100 | -0.10 | -0.01 | -0.11 | -0.08 | 0.05 | 0/3 > 0 |
| M10 - E50 (post hoc) | -0.35 | -0.01 | -0.82 | -0.39 | 0.41 | 0/3 > 0 |
| euler 10 - dopri5 | +27.75 | +29.62 | +30.17 | +29.18 | 1.27 | 3/3 > 0 |
| euler 25 - dopri5 | +6.01 | +8.51 | +8.13 | +7.55 | 1.35 | 3/3 > 0 |
| euler 50 - dopri5 | +2.27 | +3.37 | +3.28 | +2.97 | 0.61 | 3/3 > 0 |
| euler 100 - dopri5 | +0.83 | +1.24 | +1.19 | +1.09 | 0.22 | 3/3 > 0 |
| midpoint 4 - dopri5 | +14.78 | +18.85 | +16.77 | +16.80 | 2.04 | 3/3 > 0 |
| midpoint 8 - dopri5 | +2.29 | +5.45 | +4.25 | +4.00 | 1.59 | 3/3 > 0 |
| midpoint 16 - dopri5 | +0.73 | +1.22 | +1.08 | +1.01 | 0.25 | 3/3 > 0 |

### Final training loss (mean of the last 10 log rows)

* seed 0: 0.1725, last logged step 12000, 61 min
* seed 1: 0.1727, last logged step 12000, 62 min
* seed 2: 0.1729, last logged step 12000, 62 min
