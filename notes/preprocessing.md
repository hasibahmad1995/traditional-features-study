# Preprocessing

What we do to the question text before the encoders and the features, and why. The code is `src/tfstudy/preprocess.py`,
the notebook that builds the forms is `text_forms`, the exploration behind the choices is `preprocessing_check`
(6,000 tuning pairs only).

## Encoders
SBERT and raw MiniLM get the question as written, only whitespace stripped. The model card gives no cleaning steps, the
tokenizer lowercases and splits into word pieces itself, input is cut at 256 word pieces, and the output is already length 1.
Stopword removal would delete "not" and the question words. Raw MiniLM has no pooling rule, so we average the word piece
vectors (mean pooling), which is what SBERT does and what the SBERT paper found best (STS benchmark: mean 87.4, first token
86.6, max 69.9).

GloVe gets the tokens below without the stopwords (lowercase, contractions expanded) and no lemmas, because the vectors have
their own entries for "learning" and "books". Stopwords are taken out because the cosine of the averaged vectors separates
duplicates much better without them (see below). Words GloVe does not know are skipped, and a question with no known word would
get a zero vector. After averaging, the vector is rescaled to length 1. Same for the other encoders before the pair vector
is built.

## Forms of a question
* raw: the question, stripped.
* tokens: straight quotes, contractions expanded, split into words, lowercased. Numbers like 1,00,000 and 3.5 stay whole.
  Anything that is not a letter A-Z or a digit is a gap.
* tokens without stopwords: the NLTK English list (198 words) taken out.
* lemmas: each token turned into its base form by spaCy (en_core_web_trf, on the GPU, tagger and lemmatiser only). The
  tagger gets the words with their original capitals, the lemmas are lowercased afterwards. Same length as tokens.
* lemmas without stopwords: lemmas whose token is not a stopword.
* joined: the tokens joined by spaces. Character-level features read this.

## Contractions
n't becomes "not" (won't and can't become "will not" and "can not"), 'm 're 've 'll become am, are, have, will. 's after
what, who, it, that, there, he, she, here becomes "is", after any other word it is dropped (india's becomes india).
'd stays as it is: it can be would, had or did and nothing short of a parser tells which. It occurs 3 times in 12,000 questions.

MRPC and PAWS write the pieces with a space ("John 's car", "do n't"). Before the rules above, the space before 's 'm 're 've 'll 'd
and n't is removed, so "John 's" is treated like "John's". A quoted letter like 's' is left alone. Quora's tokens are the same
before and after (checked on all 8,545 and 42,766 different questions).

## Which feature reads which form
Feature numbers are from `features_to_explore_first.md`.
* raw: 1-3, 7
* tokens: 4-6, 25-28
* lemmas: 8-10, 15-17, 24, 29
* lemmas without stopwords: 12-14
* joined: 18-23

Lemmas go to every feature that asks whether a word is the same in both questions. Negation and numbers must stay as written.
Negation words are not, no, never, nor, cannot, without. If a ratio would divide by zero or a set is empty, the feature is 0.
Word counts for the weights (17) and the TF-IDF cosine (24) come from the training part only, and the weights add 1 to every
count so a word never seen in training still works.

## What the tuning pairs showed
* The text is clean. 98.7% of questions end with "?", 1% have a character outside ASCII (mostly curly quotes), maths markup,
  links and double spaces are a handful.
* The stopword list covers 49% of all tokens and contains not, no, nor and all the question words.
* 7.3% of questions contain a negation word, only 2.3% the plain word "not". Pairs where only one question has one are
  duplicates 11.9% of the time, against 36.4% for the rest.
* Removing stopwords makes 289 more pairs identical, 28% of them non-duplicates.
* A plain WordNet lemmatiser made mistakes (as to a, us to u, its to it) and was dropped for spaCy.

## GloVe checks (real vocabulary, glove.6B, 400,000 words)
* Whole contractions are not in it (don't, what's, i'm, can't, won't, isn't, india's), the pieces n't 's 'm 're 've 'll are.
  So the Stanford tokenizer splits them and expanding is needed.
* Share of our tokens GloVe knows: 98.56% without expansion, 99.33% with it. Keeping hyphenated words whole gives 99.23%,
  so we split them. The unknown rest is rare names, brands and typos.
* No tuning question has no known word.

## Left as it is
* Accented letters cut a word in two (Schrödinger becomes schr and dinger). About 20 words in 12,000 questions.
* spaCy turns best into good and better into well, so those match.
* Numbers written as words ("two") are not numbers for the number features.

## Checked with the encoders (tuning pairs, notebook `encoders`)
SBERT cuts no question (longest 86 word pieces, limit 256). For GloVe, taking the stopwords out raises the score of the
cosine alone (0.5 = coin flip, 1 = perfect) from 0.635 to 0.694 for GloVe-100 and from 0.649 to 0.724 for GloVe-300. Two
questions then have no known word and get a zero vector. The hand-crafted features and SBERT are not affected.

## Sources
* SBERT model card, https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (read)
* Reimers and Gurevych 2019, Sentence-BERT, https://arxiv.org/abs/1908.10084 (read, pooling table)
* Pennington, Socher, Manning 2014, GloVe, https://aclanthology.org/D14-1162/ (read: lowercased, Stanford tokenizer, 400,000 words)
* GloVe vectors, https://nlp.stanford.edu/projects/glove/
* Sarić et al. 2012, TakeLab, https://aclanthology.org/S12-1060/ (read: lowercase and remove punctuation before overlap, n't to not)
* Sharma et al. 2019, https://arxiv.org/abs/1907.01041 (read: punctuation removed before the features helped; counts with and without stopwords)
* Bär et al. 2012, UKP, https://aclanthology.org/S12-1059/ (read: lemmatised, stopword filter for some measures)
* Nothman, Qin, Yurchak 2018, stop word lists, https://aclanthology.org/W18-2502/ (read the start: lists are inconsistent and often do not fit the tokenizer)
* fuzzywuzzy source (installed package) and rapidfuzz docs, https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html (read: fuzzywuzzy cleans the text by default, rapidfuzz does not)
* scikit-learn TfidfVectorizer docs (smoothed idf, default token pattern drops one-letter words)
* Studies on stopword removal and stemming with transformers, Siino et al. 2024 (https://iris.unipa.it/handle/10447/622163, abstract only):
  best choice depends on task and model; nothing found that tests it on SBERT with Quora pairs.
* Negation and sentence encoders, https://arxiv.org/abs/2306.05083 and https://arxiv.org/abs/2504.00584 (summaries only)
