# Traditional features: what the papers use (read 2026-10-22)

"Read" means I extracted the paper's text and read the feature section. "Snippet" means a search summary only, so
re-check before quoting.

## Papers read

**1. Sharma, Graesser, Nangia, Evci (2019), Natural Language Understanding with the Quora Question Pairs Dataset.**
https://arxiv.org/abs/1907.01041 (read). They designed a small feature set for tree models (decision tree, random forest,
gradient boosting) by looking at the errors of earlier models, with punctuation removed first:
* length of each question, difference of lengths, ratio of lengths
* number of common lowercased words; the same count divided by the longer question's length
* the same two counts excluding stopwords
* same last word
* number of common capitalised words (count and share)
* number of common prefixes of length 3 to 6 (count and share)
* "misc": whether question 1, question 2 and both contain "not"; whether both contain the same digit; common words after stemming

They report that the counts of common-word variants helped most, then the "not" and same-digit checks; capitalised words and
prefixes helped least, but every set added something. They also say Quora itself used a random forest with hand-made features
(citing a Quora post by Dandekar, 2017; not checked). Their best model was a simple neural bag of words, ahead of the tree models.

**2. Identifying Semantically Duplicate Questions Using Data Science Approach: A Quora Case Study (2020).**
https://arxiv.org/abs/2004.11694 (read). 28 derived features on QQP:
* basic: length of each question, length difference, distinct characters per question, words per question, number of common words
* fuzzy (fuzzywuzzy): QRatio, WRatio, partial ratio, token set ratio, token sort ratio, partial token set ratio, partial token sort ratio
* distances on word vectors: word mover's distance (plain and normalised), cosine, Minkowski, cityblock, Euclidean, Jaccard, Canberra, Bray-Curtis
* shape of the vector: skewness and kurtosis of each question's vector

Best classical model: XGBoost, accuracy 0.743, F1 0.735 (their test split). Dropping 8 of the 28 features (length difference,
WRatio, Jaccard distance, three of the vector distances, two partial token ratios) changed almost nothing. The "distance" and
"vector" groups need word vectors, so they are not purely traditional; I would put them with the encoder side.

**3. Šarić et al. (2012), TakeLab, SemEval semantic text similarity.**
https://aclanthology.org/S12-1060/ (read). Features for sentence pairs, fed to support vector regression (2nd and 3rd of 89 systems):
* n-gram overlap for 1, 2 and 3 grams (harmonic mean of "how much of sentence 1 is covered by sentence 2" and the reverse),
  also on content words only and as skip-grams
* WordNet-augmented overlap (a word that is missing gets partial credit for a similar word)
* weighted word overlap (words weighted by information content)
* greedy alignment overlap, vector space similarity, syntactic role and dependency overlap
* normalised differences: sentence length, number of noun chunks, verb chunks and predicates
* numbers overlap: two features per pair (log of how many numbers appear, and overlap of the two number sets); they note
  annotators gave low scores to pairs with different numbers
* named entities: overlap of capitalised words and of entity classes (persons, organisations, locations, dates)

**4. Bär et al. (2012), UKP, best system in SemEval 2012 STS.**
https://aclanthology.org/S12-1059/ (read). Over 300 similarity scores were computed, about 20 used in the final model:
* string: longest common substring, longest common subsequence, greedy string tiling; Jaro, Jaro-Winkler, Monge-Elkan and
  Levenshtein were tried but left out because the others already covered them
* character n-grams (2 to 4) and word n-grams (1 to 4), by Jaccard and by containment, with and without stopwords
* WordNet word similarity (Resnik) and explicit semantic analysis (Wikipedia, Wiktionary)
* tried and not selected: stopword n-grams, part-of-speech n-grams, word-pair order and distance, function word frequencies,
  type-token ratio, textual entailment scores
* one number-related feature (a similarity restricted to cardinal numbers) was selected

**5. Bogdanova, dos Santos, Barbosa, Zadrozny (2015), Detecting Semantically Equivalent Questions in Online User Forums.**
https://aclanthology.org/K15-1013/ (read). Baselines on Ask Ubuntu questions: Jaccard over shingles (word n-grams of length
1 to 4) and an SVM on n-gram presence. Accuracy fell as the shingle size grew (size 1, plain word overlap, was best). The SVM
only worked well once the four Jaccard values were added as features: SVM + shingles 82.4% test accuracy, against 92.9% for a
convolutional network with in-domain word vectors. Their reading: duplicate questions are not just word overlap.

**6. UH-PRHLT at SemEval-2016 Task 3 (Franco-Salvador et al.).**
https://arxiv.org/abs/1807.11584 (read). Lexical features for question pairs: cosine on word 1- and 2-grams, character
3-grams and TF-IDF; word overlap divided by length; noun overlap (part-of-speech tagged); n-gram overlap for n = 1 to 3.

## Search-summary only

* Top-12 Kaggle write-up (https://towardsdatascience.com/identifying-duplicate-questions-on-quora-top-12-on-kaggle-4c1cf93f1c30):
  weighted word match share (inverse word frequency) was among its most important features; also graph features.
* Madnani, Tetreault, Chodorow (NAACL 2012), machine translation scores as features on MRPC; one SemEval-2015 system found
  that adding all eight hurt without selection. Fialho et al. (2019): on MRPC, lexical features needed, syntactic best.

## Features to test (nothing chosen yet)

| Family | Candidates | Where it comes from |
|---|---|---|
| Length | characters and words per question, absolute difference, ratio | 1, 2, 3 |
| Common words | count, share of the longer question, Jaccard, harmonic-mean overlap; each with and without stopwords | 1, 3, 4 |
| N-grams | bigram and trigram overlap (Jaccard / containment) | 3, 4, 5, 6 |
| Weighted overlap | overlap weighted by inverse word frequency (frequencies from training data only) | 3, Kaggle |
| Fuzzy | QRatio, partial, token sort, token set | 2 |
| Edit and substring | normalised Levenshtein, longest common substring | 4 |
| TF-IDF cosine | idf from training data only | 6 |
| Cues | "not" in one or both, same digit / numbers differ, same last word, same first word, shared capitalised words | 1, 3 |

Not used on purpose:
* Features needing word vectors or WordNet (vector distances, word mover's distance, skew/kurtosis, ESA): they belong to the
  encoder side or need extra resources.
* Question frequency and graph features from Kaggle: they describe the dataset, not the pair, and they change with our
  grouped sampling.
* Syntactic parsing features: heavy, little evidence of a gain on questions.
* MT scores (BLEU, METEOR): worth trying on MRPC only.

## Notes for later

* The thesis' 14 features are all in the first four rows (length, common words, fuzzy). It had no "not", no digit check and
  no n-grams beyond words. Source 1 says exactly those were useful on QQP.
* Source 2's feature drop and source 4's "subsumed by the others" both point to heavy overlap between features; the
  notebook will check correlation.
