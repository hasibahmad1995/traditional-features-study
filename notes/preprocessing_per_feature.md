# Preprocessing for every feature and encoder

Written 2026-10-22, updated after the user's decisions the same day. Goes with `features_to_explore_first.md` (feature
numbers), `preprocessing_evidence.md` and `research_text_forms.md` (evidence). Data facts come from the notebook
`preprocessing_check` (6,000 tuning pairs).

**Approved:** the fixes for features 17, 18-21, 25-26 and 27; features 11 and 30 dropped; mean pooling for raw MiniLM;
contractions are expanded (`'d` left alone); lemmas are used by whichever features compare word identity; vectors are
L2-normalised before the pair features are built.
Also approved: spaCy `en_core_web_trf` on the GPU as the lemmatiser.
**Not yet confirmed:** the text forms below as a set (built as written in `text_forms.ipynb`).

## Text forms (made once per question, then reused)
* **raw**: the question with surrounding whitespace stripped. Nothing else.
* **tokens**: raw, curly quotes made straight, lowercased, contractions expanded (table below), then split with
  `\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?` (numbers stay whole, everything else is a separator). A list, repeats kept. Sets are made from it.
* **tokens without stopwords**: tokens minus the NLTK English list (198 words).
* **lemmas**: the tokens, each turned into its base form (learning -> learn, books -> book, is -> be). Needs the word type
  (verb, noun, ...) from a tagger run on the token list. Stopword-free lemmas = lemmas whose surface token is not a stopword.
* **joined**: the tokens joined with single spaces. Used for every character-level feature.

### Contractions (on the lowercased text, before splitting)
| Ending | Becomes | Note |
|---|---|---|
| n't | not (don't -> do not, can't -> can not, won't -> will not) | 366 per 12,000 questions |
| 'm, 're, 've, 'll | am, are, have, will | 103, 16, 42, 6 |
| 's after what, who, it, that, there, he, she, here | is | what's alone is 159 |
| 's after any other word | dropped (india's -> india) | possessive |
| 'd | left as is | would / had / did cannot be told apart without a parser; 3 per 12,000 |

## Rules that apply to every feature
* If a ratio would divide by zero, or a set is empty, the feature is 0. I report how many pairs this hits.
* Anything learned from data (word counts for weights and idf) comes from the training part only. When a model score is
  computed, the counts come from that model's training split.
* No scaling or normalising of feature values: tree models do not need it.

## Per feature
Rule for lemmas: a feature that asks "is this the same word in both questions" reads lemmas. Character-level, length, negation and number
features read the surface text.

| # | Feature | Reads | Why this form | Evidence |
|---|---|---|---|---|
| 1-3 | characters per question, difference | raw | The paper counts all characters, punctuation and spaces. Length of the original text is what it measures. | paper 2 |
| 4-6 | words per question, difference | tokens | Number and word counts follow the same splitter as the overlap features, so they stay consistent. Numbers and stopwords count as words. | reasoned |
| 7 | length ratio | raw | same as 1-3 | paper 1 |
| 8-10 | common words, share, Jaccard | lemmas (sets for 8 and 10, lists for the divisor in 9) | Words are the unit; "learn" and "learning" should match. Stopwords kept: they are half of all tokens and include "not" and the question words. | data: `preprocessing_check`; papers 1, 3, 4 use stems or lemmas |
| 12-14 | same as 8-10 without stopwords | stopword-free lemmas | Kept as a second version because the papers use both (paper 1, paper 4) and the effect on QQP is the open question. In 289 of 6,000 pairs removal makes the word sets identical, 28% of those are non-duplicates. | data: `preprocessing_check` |
| 15-16 | bigram, trigram Jaccard | lemmas, stopwords kept | n-grams of consecutive words need the original order and the small words. A question with fewer than 2 (3) tokens has no bigrams (trigrams): empty set, feature 0. | papers 3, 4 |
| 17 | weighted overlap | lemmas, stopwords kept | Stopwords get a low weight by themselves (frequent word, low ic), so no removal needed. Weight ic(w) = ln((total + 1) / (count(w) + 1)); the +1 keeps words never seen in training defined. Counts from training questions. | paper 3 (formula); the +1 is the same idea as scikit-learn's smoothed idf |
| 18-21 | fuzzy ratios | joined | See "fuzzy" below. | checked in code |
| 22-23 | edit distance, longest common substring | joined | Character-level features need one agreed string; punctuation and case would otherwise change the score for no reason. Distance and substring divided by the longer / shorter length. | same reason as fuzzy |
| 24 | TF-IDF cosine | lemmas, stopwords kept | scikit-learn's vectoriser with our own token lists instead of its default pattern, which drops one-character words (it would drop "a", "i" and single digits). idf from the training questions, smoothed. Words not seen in fitting are ignored. | scikit-learn docs |
| 25-26 | negation in one / both | tokens before stopword removal | The stopword list contains "not", "no", "nor". Negation words: not, no, never, nor, cannot, without (n't is already "not" after expansion). | data: 7.3% of questions have one, 2.3% have "not"; one-sided negation: duplicates 11.9% vs 36.4% |
| 27-28 | same number, numbers differ | tokens (number tokens only) | The splitter keeps 1,00,000 and 3.5 whole. Numbers written as words ("two") are not handled. | reasoned; paper 3 treats numbers as a separate cue |
| 29 | same last word | lemmas (last one) | Skips the "?" that 98.7% of questions end with. | data |

### Fuzzy (18-23): what I found
* fuzzywuzzy, the package paper 2 used, cleans text by default for QRatio, WRatio, token sort and token set (all but ratio and
  partial ratio): it turns everything that is not a letter or digit into a space, lowercases and strips. It also drops non-ASCII characters.
  (read in the installed package, `fuzzywuzzy/utils.py` and `fuzz.py`)
* rapidfuzz, the package we use, does no cleaning unless asked ("Default is None"), https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html .
  Test: "What is Python?" vs "what is python" scores 100 in fuzzywuzzy, 62 to 83 in rapidfuzz.
* So the cleaning has to be done by us, the same for every score. The joined string is the same idea as fuzzywuzzy's cleaning,
  except that it keeps apostrophes inside words and numbers whole. Paper 2's `partial_ratio` ran on uncleaned text; ours runs on joined.

### Lemmatiser (approved: spaCy)
* spaCy 3.8.16 with `en_core_web_trf` 3.8.0 (transformer tagger), parser and entity recogniser switched off, on the GPU (needs
  cupy-cuda12x with the CUDA headers; spaCy reports GPU = True). It is given our tokens as a ready-made document (original
  case kept so the tagger sees "I" and names), and the lemmas are lowercased afterwards, so tokens and lemmas line up one to one.
* Why not NLTK's WordNet lemmatiser: on the tuning pairs it made mistakes (as -> a, us -> u, its -> it, physics -> physic) and in
  159 pairs the match count went down because the same word was tagged differently in the two questions. spaCy kept those words.
* Things spaCy does that should be known: best -> good (611 tokens), better -> well (95), me -> i, them -> they, her -> she,
  is/are/am/was -> be. So "best" and "good" now match as the same word.

## Encoders
| Encoder | Reads | Notes |
|---|---|---|
| SBERT, raw MiniLM | raw (contractions are not expanded, the model reads the sentence as written) | Mean pooling over the word pieces for both (approved). SBERT cuts text at 256 word pieces; the longest tuning question has 73 words, I have not counted how many are cut. SBERT's output is already length 1; raw MiniLM's is rescaled to length 1. |
| GloVe-100, GloVe-300 | tokens (contractions expanded), stopwords kept, no lemmas | See below. After averaging the word vectors, rescale to length 1. |

### GloVe: what it needs
* Same tokens as the features (lowercase, straight quotes, contractions expanded). GloVe was built from lowercased text split by the
  Stanford tokenizer (arXiv/ACL paper, read), so lowercase is required.
* No lemmas: GloVe has its own vectors for "learning" and "books"; lemmatising would discard what the vectors learned.
* Stopwords kept for now (with vs without is checked later).
* Words GloVe does not know are skipped; if none are left the vector is zero and the cosine is 0.
* Checked against the real vocabulary (glove.6B, 400,000 words, downloaded from the Stanford site):
  * It has the split pieces n't, 's, 'm, 're, 've, 'll and the word "not", but not whole contractions: don't, what's, i'm, can't,
    won't, isn't, india's are all missing. So the Stanford tokenizer splits them; expanding contractions is needed.
  * Share of our tokens that GloVe knows (tuning set, 12,000 questions): 98.56% without expansion, 99.33% with our rules.
  * Keeping hyphenated words whole gave 99.23%, slightly worse than splitting them (99.33%), so our splitter stays.
  * "1,00,000", "3.5", "c++" and "u.s." are in the vocabulary.
  * The remaining unknown tokens are rare names, brands and typos (cpec, selfie, skyrim, ...). They are skipped.
  * No question has zero known words and none is empty, so the zero-vector fallback was not needed on the tuning set.

## L2 normalising (approved)
Every question vector is rescaled to length 1 before |u-v|, u*v and the cosine are built. The cosine does not change; the other two
no longer depend on how long a vector happens to be. Zero vectors stay zero.

## Still open
* SBERT on raw vs cleaned text (needs the encoder).
* GloVe with vs without stopwords.
* The share of tokens GloVe does not know, and the number of questions SBERT truncates.
* Jaccard of two empty sets is set to 0 (scikit-learn's default for a zero division is also 0, with 1 as the option,
  https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html). Two empty questions should be rare; I will count them.
