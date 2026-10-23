Data is not committed. Where each file comes from is in the main README, under "Reproducing".

data/raw: the full Quora, MRPC and PAWS tables and the GloVe zip.
data/processed: for each dataset the pairs (`qqp_eval_30k`, `qqp_tune_6k`, `mrpc_all`, `paws_20k`), their `_text_forms`, the encoder `_vectors_<encoder>` (one row per different question) and the `_splits` (row numbers of the 10 train/test splits).
