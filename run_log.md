# Run log

One line per run: date, notebook, what was run, where the output is.

- 2026-10-21 look_at_the_data: downloaded QQP (404,290 pairs), grouped by shared question text, sampled evaluation 30,000 and tuning 6,000 (seed 42, groups above 1,000 pairs excluded). Output: data/processed/qqp_eval_30k.parquet, qqp_tune_6k.parquet; figures/*.png

2026-10-22 preprocessing_check: read the 6,000 tuning questions (contents, non-ASCII, tokenisers, stopword effect, negation). Outputs: figures/prep_raw_text_contents.png, figures/prep_stopwords.png. The rules are now in notes/preprocessing.md.

2026-10-22 text_forms: built the text forms (tokens, lemmas, stopword-free versions, joined) for the 6,000 tuning pairs with spaCy en_core_web_trf on the GPU. Output: data/processed/qqp_tune_6k_text_forms.parquet, figures/text_forms_lemma_changes.png. Packages added: spacy 3.8.16, en_core_web_trf 3.8.0, cupy-cuda12x 14.2.0 (+ctk). GloVe 6B downloaded to data/raw/glove/ (not committed).

2026-10-22 preprocessing moved into src/tfstudy/preprocess.py with tests in tests/; text_forms notebook rebuilt on it and gives the same output as before; the three preprocessing notes merged into notes/preprocessing.md.

2026-10-22 traditional_features: built the 28 features on the 6,000 tuning pairs, looked at them by label and their correlation. Figures: figures/features_by_label.png, figures/features_correlation.png.

2026-10-22 encoders: SBERT, raw MiniLM, GloVe-100 and GloVe-300 (GloVe on tokens without stopwords) vectors for the 8,545 tuning questions (GPU), cosine per pair. Figure: figures/encoders_cosine_by_label.png. Vectors saved in data/processed (not committed).

2026-10-22 text_forms: same cleaning run on the 30,000 test pairs (42,766 different questions, none shared with the tuning set). Output: data/processed/qqp_eval_30k_text_forms.parquet. Only question text read, no labels.

2026-10-22 features moved into src/tfstudy/features.py with tests in tests/test_features.py (including checks that the learned word counts come only from the questions given to WordStats and are not changed by test questions); traditional_features notebook rebuilt on it and gives the same numbers as before.

2026-10-22 encoders moved into src/tfstudy/encoders.py with tests; vectors made for the 6,000 tuning pairs and the 30,000 test pairs (42,766 different questions, 0 cut by SBERT, 18 with no known GloVe word). Labels used on the tuning pairs only.

2026-10-22 renamed the functions and tests to short names with docstrings (expand, quotes, load_spacy, make_forms, make_features, n_pieces); the three notebooks were rerun and give the same numbers; 20 tests pass.

2026-10-22 splits: 10 random grouped train/test splits of the 30,000 pairs (src/tfstudy/splits.py, tests/test_splits.py). A draw is kept only if the test part is about 6,000 pairs with the same duplicate share (within 0.5 points). Saved in data/processed/qqp_eval_30k_splits.npz. No model run, no scores looked at.

2026-10-22 timing: one fit on about 24,000 training pairs takes 0.2 to 1.7 s; Stage 1 with Optuna estimated at about 3 hours for 10 splits. Only training rows of split 0 used, nothing scored.

2026-10-22 stage 1 code written (src/tfstudy/models.py, experiment.py, scripts/run_stage1.py, tests/test_experiment.py) following notes/stage1_plan.md. Practice run on the 6,000 tuning pairs, 3 tries, 3 folds: all 36 runs of one split finished and were saved; scores not used.

2026-10-22 stage 1 real run started 08:57 (4 splits at a time, 4 threads each, 20 tries, 5 folds). First runs: Random Forest on the 28-feature table took 800 to 1,200 s, XGBoost and LightGBM about 200 s. Estimated total 9 to 11 hours. Settings kept as in notes/stage1_plan.md.

2026-10-22 stage 1 real run finished 16:43 (466 min). 360 rows, 10 splits, no errors. Analysis in notebooks/stage1_results.ipynb, rules in notes/stage1_plan.md. Cosine + hand-crafted features beat cosine alone in all 16 encoder x model comparisons, in all 10 splits each (SBERT about +4.5 F1 points).

2026-10-23 stage 1 finished on MRPC (141 min) and PAWS (411 min), 360 rows each, no errors. Analysis in notebooks/other_datasets_results.ipynb. Cosine + hand-crafted features beat cosine alone in all 16 comparisons on both. On PAWS the cosines are near chance and the 28 features alone reach AUC about 89.

2026-10-23 other direction: cosine + 28 hand-crafted features minus the 28 features alone, same test and Holm correction, all three datasets, from the saved runs (no new runs). Clear only for SBERT on Quora (+11.3 to +11.7 F1). MRPC and PAWS: no clear F1 change. Added after the first results were seen. In notebooks/other_datasets_results.ipynb.

2026-10-23 SBERT and Quora: the model card lists Quora Question Triplets (103,663). The Hub file sentence-transformers/quora-duplicates, config triplet (101,762 rows, not shown to be the same rows) holds 23.5% of our 30,000 evaluation pairs as a duplicate pair. No label was read. Not measured: whether this raised SBERT's score. Notebook sbert_quora_overlap.

2026-10-23 PAWS, each feature and each cosine alone (split 0 training pairs): SBERT cosine AUC 0.63, other cosines 0.50 to 0.56; six features at 0.72 to 0.78, the order-free word-overlap features at 0.49 to 0.50. Notebook paws_why_large_gain.

2026-10-23 word overlap in the three datasets (split 0 training pairs): PAWS pairs of both classes have a median jaccard of 0.89, Quora and MRPC differ by class. Notebook datasets_compared.

2026-10-24 clean-up: package list in pyproject.toml and requirements.txt, scripts/download_other_datasets.py (it gives the same mrpc_full and paws_full files as the ones used; checked by comparing the tables), README, notes added to stage1_plan.md. No result file or model code was changed.
