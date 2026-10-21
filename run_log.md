# Run log

One line per run: date, notebook, what was run, where the output is.

- 2026-10-21 look_at_the_data: downloaded QQP (404,290 pairs), grouped by shared question text, sampled evaluation 30,000 and tuning 6,000 (seed 42, groups above 1,000 pairs excluded). Output: data/processed/qqp_eval_30k.parquet, qqp_tune_6k.parquet; figures/*.png

2026-10-22 preprocessing_check: read the 6,000 tuning questions (contents, non-ASCII, tokenisers, stopword effect, negation). Outputs: figures/prep_raw_text_contents.png, figures/prep_stopwords.png. Decisions in notes/preprocessing_evidence.md.
