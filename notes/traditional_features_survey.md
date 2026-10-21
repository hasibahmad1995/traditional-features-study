# Traditional features: what exists (read 2026-10-22)

Only search summaries were read unless marked "checked". The two pages I tried to open directly (arXiv 2004.11694 as PDF, the Towards Data Science top-12 write-up) did not load, so everything below is snippet level and should be re-checked before quoting.

## What people used on Quora pairs

* Length: characters and words per question, absolute differences, with and without spaces.
  (student projects, Keras project README)
* Word overlap: shared words / total distinct words, Jaccard, bigram overlap.
  A top-12 Kaggle write-up reports that a weighted word match share (each word weighted by inverse corpus frequency)
  was among its most important features. https://towardsdatascience.com/identifying-duplicate-questions-on-quora-top-12-on-kaggle-4c1cf93f1c30
* Fuzzy string scores (fuzzywuzzy / rapidfuzz): ratio, partial ratio, token sort ratio, token set ratio.
  Token sort sorts the words before comparing, so "MI vs RCB" and "RCB vs MI" score 100.
  https://arxiv.org/pdf/2004.11694 , https://towardsdatascience.com/finding-duplicate-quora-questions-using-machine-learning-249475b7d84d/
* Edit distance (Levenshtein) and TF-IDF distances (Keras project README).
* Scale: a top-2% Kaggle solution used almost 200 hand-made features plus neural net predictions; a top-12 one used about 70.
* Question frequency and graph features ("magic" features): how often a question text appears in the data, and
  shared neighbours in the question graph. Mentioned in the same write-ups. Details not read.

## Other tasks, same idea

* Paraphrase detection on MRPC: machine-translation scores (BLEU, METEOR and others) as features worked well in
  Madnani, Tetreault, Chodorow (NAACL 2012), https://preview.aclanthology.org/stats/N12-1019/ ; but one SemEval-2015
  system found that adding all eight hurt without feature selection (S15-2005).
* Fialho et al. (SLATE 2019) on MRPC: semantic features gave no gain; syntactic features were best, but only together with
  lexical ones. https://drops.dagstuhl.de/opus/volltexte/2019/10876
* Negation and number mismatch checks appear in a duplicate-question paper for e-learning (arXiv 2301.05150, snippet).
  I found no source that lists them as standard Quora features, so those are my own additions and are marked that way below.

## Families to test (nothing chosen yet)

| Family | Candidates | Source |
|---|---|---|
| Length | chars and words per question, abs difference, ratio | common |
| Overlap | shared words, Jaccard, overlap coefficient, bigram overlap; each with and without stopwords | common |
| Weighted overlap | overlap weighted by inverse word frequency (frequencies from training data only) | Kaggle write-up |
| Fuzzy | ratio, partial ratio, token sort, token set, normalised Levenshtein | common |
| Lexical cosine | TF-IDF cosine (idf from training data only) | Keras README |
| Cues | numbers differ, negation word in one question only, first (question) word same | mine |
| MT scores | BLEU / METEOR | MRPC papers; only worth it for MRPC |

## Left out on purpose

* Question frequency and graph features. They describe where a question sits in the whole dataset, not the text of the pair.
  They also change with our grouped sampling, and a model that uses them would not work on a new pair.
  I will say so in the write-up.

## Next

Build the candidates on the 30,000 evaluation pairs, look at each family's signal (distribution by label, correlation between
features), and keep a small set. The thesis' 14 features are the starting point to compare against (one of them,
jaccard_similarity, was an exact copy of common_word_ratio).
