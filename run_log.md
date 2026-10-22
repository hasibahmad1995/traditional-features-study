# Run log

One line per run: date, notebook, what was run, where the output is.

- 2026-10-21 look_at_the_data: downloaded QQP (404,290 pairs), grouped by shared question text, sampled evaluation 30,000 and tuning 6,000 (seed 42, groups above 1,000 pairs excluded). Output: data/processed/qqp_eval_30k.parquet, qqp_tune_6k.parquet; figures/*.png

2026-10-22 preprocessing_check: read the 6,000 tuning questions (contents, non-ASCII, tokenisers, stopword effect, negation). Outputs: figures/prep_raw_text_contents.png, figures/prep_stopwords.png. Decisions in notes/preprocessing_evidence.md.

2026-10-22 text_forms: built the text forms (tokens, lemmas, stopword-free versions, joined) for the 6,000 tuning pairs with spaCy en_core_web_trf on the GPU. Output: data/processed/qqp_tune_6k_text_forms.parquet, figures/text_forms_lemma_changes.png. Packages added: spacy 3.8.16, en_core_web_trf 3.8.0, cupy-cuda12x 14.2.0 (+ctk). GloVe 6B downloaded to data/raw/glove/ (not committed).
