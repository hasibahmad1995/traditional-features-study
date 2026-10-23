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

## Rules for the analysis
Written before any test score was opened. They are not changed after seeing the scores.

* Main measure: F1 at threshold 0.5, the one Optuna used. AUC and log loss are shown as a check, because they do not depend on
  the threshold. Accuracy, precision and recall are shown but not tested.
* First set of comparisons: cosine + 28 hand-crafted features minus cosine alone, for 4 encoders x 4 models = 16 comparisons.
  Second set: the 28 hand-crafted features alone minus cosine alone, also 16. Each set is its own family.
* For each comparison: the 10 differences (one per split), their mean, the corrected resampled t-test (variance times
  1/10 + n_test / n_train, 9 degrees of freedom), the 95% interval, and how many of the 10 splits are positive.
* Many tests are made, so p-values are also given after the Holm correction within each family. A result counts as clear only
  if it holds after Holm. Interval and size in F1 points are given next to every p-value.
* No pooling over models or encoders. No test of whether one model is better than another (not asked in Stage 1).
* Checks before reading any result: 360 rows, no missing values, same n_train and n_test per split, no run with F1 of 0.
  A broken run is reported and fixed by re-running it with the same settings, never by dropping it.
* Also reported: inner F1 against test F1 (to see if tuning over-fits), and how often a chosen setting sits at the edge of its
  search range (to see if the range was too narrow). These are only looked at, nothing is re-tuned.
* Nothing is added after the fact: no extra models, no dropped splits, no new thresholds.
* Limits to state in the report: one sample of 30,000 pairs from one dataset; the 10 splits overlap, so the corrected test is an
  approximation; SBERT may have seen Quora pairs in training; the threshold is fixed at 0.5; 20 Optuna tries per run.

## MRPC and PAWS
The same Stage 1, on two more datasets, to see if the result holds outside Quora.
* Data: all 5,801 MRPC pairs (`mrpc_all`) and 20,000 PAWS pairs (`paws_20k`, drawn by whole groups with the paraphrase share kept
  at 44.2%). No tuning part: nothing is explored or tuned on them with labels. Preprocessing and the 28 hand-crafted features are as
  set on Quora. The only addition is `join_pieces` (the space before 's 'm 're 've 'll 'd n't and 't after an n is removed), found
  by looking at the text without labels. Quora's tokens are unchanged by it.
* Same 10 grouped splits made by `make_splits`, the same nine tables, four models, Optuna (20 tries, 5-fold inside training) and
  F1 at 0.5. Nothing is chosen from test scores.
* Same analysis rules as above, one dataset at a time (the Holm correction is within each dataset's 16 comparisons).
* Scores are not compared across datasets, because the paraphrase shares differ (Quora 34%, MRPC 67%, PAWS 44%). What is compared
  is the gain from the hand-crafted features inside each dataset.
* Order: MRPC first (small), then PAWS. Results in `results/mrpc_all` and `results/paws_20k`.

## Added after the results were seen
These were not in the plan above. They were added after the scores were opened, so they are descriptions and not pre-planned tests.
* The other direction: cosine + 28 hand-crafted features minus the 28 features alone, same test and same Holm correction, all
  three datasets, from the saved runs. Result in `notebooks/other_datasets_results.ipynb`.
* SBERT and Quora: how many of our evaluation pairs are in a Hub copy of Quora duplicate pairs in SBERT's training format
  (`notebooks/sbert_quora_overlap.ipynb`). It is a similar file, not shown to be the exact rows SBERT used.
* PAWS: each hand-crafted feature and each cosine alone, and word overlap in the three datasets, on the training pairs of split 0
  (`notebooks/paws_why_large_gain.ipynb`, `notebooks/datasets_compared.ipynb`).

Not done: a threshold chosen inside training, a control with random columns instead of the features, a look at how similar the
28 features are to each other, and Stage 2 (the whole encoder vector instead of one cosine).
