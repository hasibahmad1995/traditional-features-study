# Hand-crafted features on top of a sentence encoder

This project redoes one experiment from my MSc thesis (University of Helsinki) with proper splits and statistics. The thesis
asked whether hand-crafted text-similarity features still help when a sentence encoder is already used for duplicate question
detection. Here the question is asked again on three datasets, and every step is written down so it can be traced.

## The question

Does a tree model get better when the 28 hand-crafted features are added to the cosine similarity of an encoder? Each encoder
is squeezed into one number, the cosine of the two sentence vectors. This is the setting of the thesis ("Stage 1"). Using the
whole encoder vector ("Stage 2") is not done yet.

* Encoders: SBERT `all-MiniLM-L6-v2`, the same network without the sentence training (`nreimers/MiniLM-L6-H384-uncased`, mean
  pooling), GloVe-100 and GloVe-300.
* Models: Random Forest, XGBoost, LightGBM, CatBoost.
* Tables per split: the 28 features alone; for each encoder the cosine alone and the cosine plus the 28 features.
  9 tables x 4 models = 36 runs per split.
* The 28 features are listed in `notes/features_survey.md` and `src/tfstudy/features.py`.

## Data

Each dataset is a list of sentence pairs. A pair is labelled as a paraphrase (the two sentences mean the same) or not.

* **Quora Question Pairs.** Pairs of questions from the Quora website. Quora created the data for a Kaggle competition (card of
  the Hugging Face copy). The full set has 404,290 pairs, 36.9% of them labelled duplicate. The questions are short (median
  10 words). The card does not say how the labels were made.
* **MRPC (Microsoft Research Paraphrase Corpus).** Sentence pairs "automatically extracted from online news sources, with human
  annotations for whether the sentences in the pair are semantically equivalent" (card of GLUE, which cites Dolan and Brockett
  2005). 5,801 pairs, 67.2% paraphrase. The sentences are longer (median 22 words).
* **PAWS-Wiki.** Sentence pairs built from Wikipedia text so that pairs of both kinds share most of their words. The authors made
  them by swapping words, which keeps the same words in a different order, and by back-translation, and five people judged each
  pair (card of PAWS, Zhang, Baldridge and He 2019). The card gives this kind of pair as the motivation: "flights from New York to
  Florida" and "flights from Florida to New York" use the same words and do not mean the same. I use the `labeled_final` version:
  65,401 pairs, 44.2% paraphrase, median 21 words.

What I took from each:

| Dataset | Pairs used | Paraphrase share | How taken |
|---|---|---|---|
| Quora | 30,000 (plus a separate 6,000 used only to explore preprocessing and features) | 34.2% | random, whole groups of linked pairs; groups above 1,000 pairs left out |
| MRPC | 5,801 (all) | 67.2% | none |
| PAWS-Wiki | 20,000 | 44.2% | whole groups, paraphrase share kept |

**Groups.** A group is a set of pairs tied together by shared questions. Take the pairs (A, B), (B, C), (C, D) and (E, F). The
first three are one group, because B and C each appear in two pairs. (E, F) is a group of its own. If (A, B) were in the
training part and (C, D) in the test part, the model would see B and C in training and be tested on them again. So a group is
never split between training and test. In Quora, groups above 1,000 pairs were left out, which removed 8.5% of the pairs.

MRPC and PAWS have no tuning part, since they are small; only label-free looks (missing values, odd text) were used there.
The scores of different datasets cannot be compared with each other, because the paraphrase shares differ. Always answering
"paraphrase" gives an F1 of about 51 on Quora, 80.4 on MRPC and 61.3 on PAWS.

## Method

* 10 random grouped train/test splits per dataset (about 80% / 20%).
* Everything learned from data comes from the training part of the split: word counts for two of the features, the settings
  of the models, the model itself. Test labels are used only for the final score. Tests in `tests/` check the main leak points.
* Settings: Optuna, 20 tries per run, 5-fold grouped cross-validation inside the training pairs, F1 at threshold 0.5.
* Comparison: for each encoder and model, I take the difference in F1 between two tables in each of the 10 splits and test
  whether the average difference is different from zero (a gain or a loss both count). The test is the corrected resampled t-test of Nadeau and Bengio. An ordinary
  t-test treats the 10 splits as independent, but their training parts share most of their pairs, so it would be too sure of
  itself. The correction makes the interval wider to allow for that. The split is the repeat, not the model.
* Many comparisons at once: each of the three questions below has 16 comparisons per dataset (4 encoders x 4 models), and
  each one is checked for luck. When 16 things are checked, luck alone will often make at least one of them look real: if
  nothing were going on and each were checked at the usual 5% level, the chance of at least one false "clear" would be about
  56% (1 - 0.95^16, if the checks were independent). The Holm correction (Holm 1979) is a stricter rule for this case. The 16
  comparisons are lined up from the one least likely to be luck to the one most likely; the first must pass 5% / 16, the next
  5% / 15, and so on; at the first one that fails, it and all the ones after it count as not clear. With this rule the chance
  of even one false "clear" among the 16 is at most 5%. In the results it changed the answer in 2 of the 144 comparisons
  (Quora, cosine added to the features, GloVe-300 with XGBoost and with CatBoost).
* All comparisons are reported. The rules are in `notes/stage1_plan.md`, written before any test score was opened.

## Results

All numbers are F1 points (x100), from `notebooks/stage1_results.ipynb` and `notebooks/mrpc_paws_results.ipynb`. For each
encoder there are three tables: the 28 features alone, the cosine alone, and the cosine plus the 28 features. Comparing them
two at a time answers three questions:

| Question | Comparison | Planned before the runs? |
|---|---|---|
| 1. Are the 28 features alone better than the cosine alone? | features alone minus cosine alone | yes |
| 2. Do the features add something to the cosine? | cosine + features minus cosine alone | yes |
| 3. Does the cosine add something to the features? | cosine + features minus features alone | no, added after the first results were seen |

Each cell below is the range over the four models. "Clear" means the difference holds after the Holm correction.

**1. The 28 features alone against the cosine alone** (positive means the features are better):

| Encoder | Quora | MRPC | PAWS |
|---|---|---|---|
| SBERT | -7.0 to -6.6 | +1.3 to +2.1 | +31.5 to +33.0 |
| raw MiniLM | +9.7 to +12.4 | +2.6 to +3.1 | +36.6 to +43.6 |
| GloVe-100 | +10.9 to +18.1 | +3.8 to +3.9 | +55.5 to +64.1 |
| GloVe-300 | +8.8 to +15.4 | +3.3 to +3.7 | +54.0 to +63.1 |

47 of the 48 are clear; the one that is not is SBERT with Random Forest on MRPC. On Quora, SBERT's cosine alone is better than
the 28 features together. In every other case the features alone are better than the cosine alone.

**2. Adding the 28 features to the cosine** (all 48 are clear):

| Encoder | Quora | MRPC | PAWS |
|---|---|---|---|
| SBERT | +4.4 to +4.8 | +1.8 to +2.3 | +31.5 to +33.6 |
| raw MiniLM | +9.9 to +12.9 | +2.8 to +3.3 | +36.5 to +43.8 |
| GloVe-100 | +11.5 to +18.4 | +3.8 to +3.9 | +55.5 to +64.2 |
| GloVe-300 | +9.4 to +15.9 | +3.1 to +3.9 | +54.0 to +63.2 |

The weaker the cosine, the bigger the gain. On PAWS the cosines alone are close to chance (AUC 0.50 to 0.63 on training
pairs), so the large gains mostly show a weak starting point. In the same pairs, six of the 28 features (partial fuzzy match,
fuzzy ratio, longest common substring, trigram overlap, edit distance, bigram overlap) have an AUC of 0.72 to 0.78 alone,
while the features that only count shared words are at 0.49 to 0.51. In PAWS the two sentences of a pair share nearly all
their words in both classes (median jaccard 0.89), which is not the case in Quora and MRPC.

**3. Adding the cosine to the 28 features** (added after the first results were seen):

| | F1 change | Clear after Holm |
|---|---|---|
| Quora, SBERT | +11.3 to +11.7 | yes, all four models |
| Quora, other encoders | +0.1 to +0.7 | none |
| MRPC | -0.3 to +0.5 | none |
| PAWS | -0.2 to +0.7 | none |

"Not clear" means the data cannot tell it from zero. On MRPC and PAWS the intervals are about one point wide.

**In short:**

| | 1. Features alone better? | 2. Features add to the cosine? | 3. Cosine adds to the features? | What it means |
|---|---|---|---|---|
| Quora, SBERT | no | yes | yes | the two complement each other |
| Quora, other encoders | yes | yes | nothing clear | the features do the work |
| MRPC | yes (one SBERT case not clear) | yes | nothing clear | the features do the work |
| PAWS | yes | yes | nothing clear | the features do the work |

The cosine alone was never enough: adding the features helped in all 48 comparisons. Only SBERT on Quora adds something the
features do not already give, and that is the case with the open point about SBERT's training data (see Limits).

## Limits

* One sample per dataset: 30,000 Quora pairs, 20,000 PAWS pairs, and all of MRPC. Another sample could give somewhat different
  numbers. The 10 train/test splits come from the same pairs, so two training parts share most of their pairs and the 10
  scores are not independent. The correction of Nadeau and Bengio widens the interval to allow for this, but it is an
  approximation, not an exact fix.
* SBERT and Quora: the model card of SBERT lists Quora Question Triplets (103,663) as training data. A similar file on the
  Hugging Face Hub (101,762 triplets, not shown to be the same rows) contains 23.5% of our Quora pairs as duplicate pairs. I did
  not measure whether this raised SBERT's score, so the SBERT result on Quora stays an open point.
* Each encoder is reduced to one cosine. The conclusions are about that number, not about the whole encoder.
* Threshold fixed at 0.5, 20 tries per run. The chosen tree depth was often the smallest or the largest value allowed (in 20
  to 33 of the 90 runs of Random Forest, XGBoost and CatBoost, in all three datasets; for LightGBM the depth was not searched), so a wider range might have done better. The range was the same
  for all tables. Only the winning setting of each run was saved, not the other tries, so this cannot be checked from the
  saved results. The inner cross-validation F1 was about 1.3 to 1.8 points below the test F1 on
  Quora and within one point on MRPC and PAWS, so there is no sign that the tuning over-fitted.
* PAWS pairs are built so that both classes share almost all their words. The PAWS results describe that dataset.
* Small known issues in the text handling: the word splitter cuts words at accented letters; spaCy lemmatises "best" as "good"
  and "better" as "well"; `'d` is not expanded; numbers written as words are missed by the number features; initials such as
  "U.S." and decades such as "1980s" leave single letters in MRPC and PAWS.

## Not done

A threshold chosen inside training; a control that adds random columns instead of the features; Stage 2; the question why
SBERT beats GloVe.

## Reproducing

1. `pip install -e ".[dev]"` (exact versions used are in `requirements.txt`), then `python -m spacy download en_core_web_trf`.
   Download `glove.6B.zip` from https://nlp.stanford.edu/projects/glove/ into `data/raw/glove/`.
2. Quora: run the notebooks `look_at_the_data` (downloads Quora and draws the 30,000 and 6,000 samples), `text_forms`,
   `encoders`, `splits`.
3. MRPC and PAWS: `python scripts/download_mrpc_paws.py`, then the notebooks `mrpc_paws_sampling`,
   `mrpc_paws_text_forms`, `mrpc_paws_vectors`, `mrpc_paws_splits`.
4. Stage 1, for each dataset (on the laptop used here, 4 splits at a time: 466 min for Quora, 141 for MRPC, 411 for PAWS):
   `python scripts/run_stage1.py --which qqp_eval_30k --out results/stage1`, and the same with `--which mrpc_all --out results/mrpc_all`
   and `--which paws_20k --out results/paws_20k`. Finished runs are skipped when it is started again.
5. Analysis: `stage1_results`, `mrpc_paws_results`, and the looks `paws_alone`, `word_overlap`, `sbert_overlap`.
6. Tests: `pytest`. The one test that needs the data files is skipped when they are not there.

The data are not in the repository. The result files of all runs are in `results/`.

## Folders

* `src/tfstudy/`: preprocessing, features, encoders, splits, models, one-split runner, analysis.
* `scripts/`: the Stage 1 runner and the download script.
* `notebooks/`: the work, with the figures also saved in `figures/`. Besides the ones in "Reproducing": `preprocessing_check` and
  `traditional_features` (exploring preprocessing and the features on the Quora tuning pairs), `mrpc_paws_look` and
  `mrpc_paws_exploration` (first look at MRPC and PAWS, which led to the text rules and to not using the official splits).
* `notes/`: the plan, the preprocessing rules, the feature list and the literature survey.
* `run_log.md`: one line per run.
