# Stage 1 plan

Written before the run, and followed during it. If something has to change, change it here first.

Question: does adding the 28 hand-crafted features to an encoder's cosine (the encoder squeezed into one similarity number)
improve a tree model? Same setting as the thesis, run with proper splits and statistics.

## What is run
* Data: the 30,000 Quora pairs (`qqp_eval_30k`), their text forms, the encoder vectors, and the 10 saved splits.
* Nine tables per split: the 28 features alone; for each of SBERT, raw MiniLM, GloVe-100 and GloVe-300, the cosine alone and the
  cosine plus the 28 features.
* Four models on every table: Random Forest, XGBoost, LightGBM, CatBoost. 9 x 4 = 36 runs per split, 360 in all.

## What happens in one split
1. Train part (about 24,000 pairs) and test part (about 6,000 pairs) come from the saved split. Check that no group is on both sides.
2. The word counts for the weighted overlap and the TF-IDF cosine are learned from the training questions only.
3. Features and cosines are made for train and test pairs with those counts. Labels are not used here.
4. For each table and model, Optuna tries 20 sets of settings. Each set is scored by 5-fold cross-validation inside the
   training pairs only (folds keep linked pairs together), on F1 at threshold 0.5 like the thesis. The best set wins.
5. The model is fitted on all training pairs with the winning settings and scored once on the test part: F1, accuracy,
   precision, recall, AUC, log loss. Test labels are touched only in this step.
6. The result row is saved right away (one file per split), so a stop loses at most one run and a restart skips what is done.

## Leakage rules
* Anything learned from data is learned from the training part of the split: word counts, Optuna, model fitting.
* The test part goes through transforms only, and its labels are used only for the final score.
* Linked pairs stay on one side (checked with an assert in every split, and by a test).
* A test checks that the training tables do not change when the test pairs are removed, and that no labels are passed in.
* Nothing is chosen by looking at test scores. The settings, the metric and the models are fixed in this plan.

## After the run
* Per encoder and model: the difference (with features minus without) in each of the 10 splits. The corrected resampled
  t-test (Nadeau and Bengio: variance times 1/10 + test size / train size) gives the interval and the p-value. The split is the
  replicate, the models are not.
* Also the 28 features alone against each cosine alone.
* Report every comparison, not only the good ones. The models are four different tests of the same question, not
  repeated measurements, so no pooling over models.

## Order of work
1. Code (`src/tfstudy/models.py`, `experiment.py`, `scripts/run_stage1.py`) and tests.
2. Practice run on the 6,000 tuning pairs, one split, 3 tries, to catch mistakes. Its scores mean nothing.
3. The real run on the 30,000 pairs, 4 splits at a time on the CPU, laptop plugged in and kept awake.
4. Analysis notebook `stage1_results`.
5. Then MRPC and a PAWS sample through the same code.
