# Preprocessing for every feature and encoder

Written 2026-10-22. Goes with `features_to_explore_first.md` (feature numbers) and `preprocessing_evidence.md` (evidence on
stopwords and encoders). Data facts come from the notebook `preprocessing_check` (6,000 tuning pairs).

## Text forms (made once per question, then reused)
* **raw**: the question with surrounding whitespace stripped. Nothing else.
* **tokens**: raw, curly quotes made straight, lowercased, split with `\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?`
  (numbers and contractions stay whole, everything else is a separator). A list, repeats kept. Sets are made from it.
* **tokens without stopwords**: tokens minus the NLTK English list (198 words).
* **joined**: the tokens joined with single spaces. Used for every character-level feature.

## Rules that apply to every feature
* If a ratio would divide by zero, or a set is empty, the feature is 0. I report how many pairs this hits.
* Anything learned from data (word counts for weights and idf) comes from the training part only. When a model score is
  computed, the counts come from that model's training split.
* No scaling or normalising of feature values: tree models do not need it.

## Per feature
| # | Feature | Reads | Why this form | Evidence |
|---|---|---|---|---|
| 1-3 | characters per question, difference | raw | The paper counts all characters, punctuation and spaces. Length of the original text is what it measures. | paper 2 |
| 4-6 | words per question, difference | tokens | Number and word counts follow the same splitter as the overlap features, so they stay consistent. Numbers and stopwords count as words. | reasoned |
| 7 | length ratio | raw | same as 1-3 | paper 1 |
| 8-10 | common words, share, Jaccard | tokens (sets for 8 and 10, lists for the divisor in 9) | Words are the unit. Lowercasing and quote fixing so "What's" and "What’s" match. Stopwords kept: they are half of all tokens and include "not" and the question words. | data: `preprocessing_check` |
| 12-14 | same as 8-10 without stopwords | tokens without stopwords | Kept as a second version because the papers use both (paper 1, paper 4) and the effect on QQP is the open question. In 289 of 6,000 pairs removal makes the word sets identical, 28% of those are non-duplicates. | data: `preprocessing_check` |
| 15-16 | bigram, trigram Jaccard | tokens, stopwords kept | n-grams of consecutive words need the original order and the small words. A question with fewer than 2 (3) tokens has no bigrams (trigrams): empty set, feature 0. | papers 3, 4 |
| 17 | weighted overlap | tokens, stopwords kept | Stopwords get a low weight by themselves (frequent word, low ic), so no removal needed. Weight ic(w) = ln((total + 1) / (count(w) + 1)); the +1 keeps words never seen in training defined. Counts from training questions. | paper 3 (formula); the +1 is the same idea as scikit-learn's smoothed idf |
| 18-21 | fuzzy ratios | joined | See "fuzzy" below. | checked in code |
| 22-23 | edit distance, longest common substring | joined | Character-level features need one agreed string; punctuation and case would otherwise change the score for no reason. Distance and substring divided by the longer / shorter length. | same reason as fuzzy |
| 24 | TF-IDF cosine | tokens, stopwords kept | scikit-learn's vectoriser with our splitter instead of its default pattern, which drops one-character words (it would drop "a", "i" and single digits). idf from the training questions, smoothed. Words not seen in fitting are ignored. | scikit-learn docs |
| 25-26 | negation in one / both | tokens before stopword removal | The stopword list contains "not", "no", "nor". Negation words: not, no, never, nor, cannot, without, anything ending in n't. | data: 7.3% of questions have one, 2.3% have "not"; one-sided negation: duplicates 11.9% vs 36.4% |
| 27-28 | same number, numbers differ | tokens (number tokens only) | The splitter keeps 1,00,000 and 3.5 whole. Numbers written as words ("two") are not handled. | reasoned; paper 3 treats numbers as a separate cue |
| 29 | same last word | tokens (last one) | Skips the "?" that 98.7% of questions end with. | data |
| 30 | shared capitalised words | raw | Case is needed, so tokens cannot be used. Skip each question's first word (sentence start), and skip "I" and its contractions: "i" occurs about 2,800 times in 12,000 questions. Punctuation stripped from each word first. | data: almost every question starts with a capital |

### Fuzzy (18-23): what I found
* fuzzywuzzy, the package paper 2 used, cleans text by default for QRatio, WRatio, token sort and token set (all but ratio and
  partial ratio): it turns everything that is not a letter or digit into a space, lowercases and strips. It also drops non-ASCII characters.
  (read in the installed package, `fuzzywuzzy/utils.py` and `fuzz.py`)
* rapidfuzz, the package we use, does no cleaning unless asked ("Default is None"), https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html .
  Test: "What is Python?" vs "what is python" scores 100 in fuzzywuzzy, 62 to 83 in rapidfuzz.
* So the cleaning has to be done by us, the same for every score. The joined string is the same idea as fuzzywuzzy's cleaning,
  except that it keeps apostrophes inside words and numbers whole. Paper 2's `partial_ratio` ran on uncleaned text; ours runs on joined.

## Encoders
| Encoder | Reads | Notes |
|---|---|---|
| SBERT, raw MiniLM | raw | Models read the whole sentence; nothing is removed. SBERT cuts text at 256 word pieces; the longest tuning question has 73 words, I have not counted how many are cut. |
| GloVe-100, GloVe-300 | tokens, stopwords kept | Vectors are lowercase, looked up word by word, averaged. Words missing from GloVe are skipped; if none are left the vector is zero and the cosine is 0. Skipping is the usual baseline but loses information (arXiv 2502.14620, 1808.03299, 2007.07318; summaries only). How many of our tokens GloVe knows is not checked; if contractions like "don't" turn out missing, I will split them for GloVe only. |

## Still open
* SBERT on raw vs cleaned text (needs the encoder).
* Stopwords for GloVe, with vs without.
* The share of tokens GloVe does not know, and the number of questions SBERT truncates.
* Jaccard of two empty sets is set to 0 (scikit-learn's default for a zero division is also 0, with 1 as the option,
  https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html). Two empty questions should be rare; I will count them.
