# Hand-crafted features to explore first

Written 2026-10-22. Starting list, not the final set. 30 candidates, 28 after dropping features 11 and 30.

## How to read this
* "Source" gives the paper where the feature (or its idea) appears. "Adapted" means the paper has the idea but I changed the
  detail, and I say how. "Mine" means I added it and no paper in the survey lists it.
* Full references are at the bottom. All six papers were read in full text unless marked.

## Rules for exploring them
* Explore and choose on the 6,000 tuning pairs only. The 30,000 evaluation pairs are not touched until the final runs.
* Anything learned from data (word frequencies for idf) is computed on training data only.
* Words: lowercase the text, remove punctuation, split on spaces. Call the word lists T1, T2 (repeats kept) and the word sets W1, W2.
* Stopword version: the same, with the NLTK English stopword list removed.
* "Not" is checked on the word lists before stopword removal (the list contains "not").
* Capitalised-word and fuzzy features use the original text.

## The 30 features

### Length
| # | Feature | How to compute | Source |
|---|---|---|---|
| 1 | chars_q1 | number of characters in q1, punctuation and spaces included | [2] |
| 2 | chars_q2 | same for q2 | [2] |
| 3 | chars_diff | abs(chars_q1 − chars_q2) | [1], [2], [3] |
| 4 | words_q1 | len(T1) | [2] |
| 5 | words_q2 | len(T2) | [2] |
| 6 | words_diff | abs(len(T1) − len(T2)) | [3] (sentence length difference), [2] |
| 7 | length_ratio | shorter / longer in characters | [1] |

### Common words
| # | Feature | How to compute | Source |
|---|---|---|---|
| 8 | common_words | number of distinct words in both: \|W1 ∩ W2\| | [1], [2] |
| 9 | common_share | feature 8 divided by the word count of the longer question, max(len(T1), len(T2)) | [1] |
| 10 | jaccard | \|W1 ∩ W2\| / \|W1 ∪ W2\| | [4], [5] (word n-gram Jaccard with n = 1) |
| 11 | ~~overlap_harmonic~~ DROPPED | 2·\|W1 ∩ W2\| / (\|W1\| + \|W2\|): the harmonic mean of "share of q1 found in q2" and "share of q2 found in q1". This is the Dice coefficient. Dropped before any data: Dice = 2J / (1 + J) where J is the Jaccard (feature 10), so it is the same ranking and tree models cannot use it differently. | [3] (n-gram overlap formula, n = 1) |
| 12 | common_words_nostop | feature 8 on stopword-free sets | [1] |
| 13 | common_share_nostop | feature 9 on stopword-free lists | [1] |
| 14 | jaccard_nostop | feature 10 on stopword-free sets | [4] (adapted: they use Jaccard on 2- and 4-grams without stopwords) |

### N-grams
| # | Feature | How to compute | Source |
|---|---|---|---|
| 15 | bigram_jaccard | Jaccard of the sets of consecutive word pairs | [4], [5], [6] |
| 16 | trigram_jaccard | Jaccard of the sets of consecutive word triples | [4], [5], [6] |

### Weighted overlap
| # | Feature | How to compute | Source |
|---|---|---|---|
| 17 | weighted_overlap | give each word the weight ic(w) = ln((total word count + 1) / (count of w + 1)), so rare words weigh more (the +1 keeps words never seen in training defined). Coverage of q2 by q1 = sum of ic over the shared words / sum of ic over the words of q2; same the other way; the feature is their harmonic mean. | [3] (adapted: they take word counts from Google Books n-grams, I take them from the training questions; the exact coverage formula was cut off in my text extract, so this is the standard form). The Kaggle top-12 write-up also reports inverse-frequency weighted word share as an important feature (summary only). |

### Fuzzy string scores (rapidfuzz, 0 to 100, on the "joined" string, see `preprocessing.md`)
| # | Feature | How to compute | Source |
|---|---|---|---|
| 18 | fuzzy_qratio | quick ratio: similarity of the two whole strings | [2] |
| 19 | fuzzy_partial | best match of the shorter string against any piece of the longer string | [2] |
| 20 | fuzzy_token_sort | sort the words alphabetically in both, then compare the strings | [2] |
| 21 | fuzzy_token_set | compare the shared words with the leftover words of each question and take the best score | [2] |

Note: [2] used the fuzzywuzzy package. rapidfuzz is faster and gives slightly different scores, so I only claim the same idea.

### Edit and substring
| # | Feature | How to compute | Source |
|---|---|---|---|
| 22 | levenshtein_norm | 1 − (character edit distance / length of the longer string) | [4] (they tried Levenshtein; the normalisation is mine) |
| 23 | longest_common_substring | length of the longest run of characters in both, divided by the length of the shorter question | [4] (adapted: they use the raw measure; the division is mine) |

### Lexical cosine
| # | Feature | How to compute | Source |
|---|---|---|---|
| 24 | tfidf_cosine | cosine of the TF-IDF vectors of the two questions over words (idf from training questions) | [6] |

### Cues
| # | Feature | How to compute | Source |
|---|---|---|---|
| 25 | negation_in_one | 1 if a negation word (not, no, never, nor, cannot, without, or a word ending in n't) is in exactly one question | [1] (adapted: they use "q1 contains not", "q2 contains not", "both"; I make one-only explicit and widen "not" to the word set above, because plain "not" is only 2.3% of questions against 7.3% for the set, see `preprocessing_check`) |
| 26 | negation_in_both | 1 if such a word is in both | [1] (adapted, same widening) |
| 27 | same_number | 1 if the two questions share at least one number (numbers are read whole by our word splitter, so 1,00,000 or 3.5 is one number) | [1] (adapted: they check for a shared digit; whole numbers are more exact) |
| 28 | numbers_differ | 1 if both contain numbers and the sets of numbers are not identical | [3] (adapted from their number-overlap features, which go back to Socher et al. 2011, not read) |
| 29 | same_last_word | 1 if the last word is the same | [1] |
| 30 | ~~common_capitalised~~ DROPPED | Dropped on your decision (2026-10-22). It counted capitalised words found in both questions; most capitals are sentence starts or "I". | [1] |

## References
1. Sharma, Graesser, Nangia, Evci (2019). Natural Language Understanding with the Quora Question Pairs Dataset. https://arxiv.org/abs/1907.01041
2. Identifying Semantically Duplicate Questions Using Data Science Approach: A Quora Case Study (2020). https://arxiv.org/abs/2004.11694
3. Šarić, Glavaš, Karan, Šnajder, Dalbelo Bašić (2012). TakeLab: Systems for Measuring Semantic Text Similarity. https://aclanthology.org/S12-1060/
4. Bär, Biemann, Gurevych, Zesch (2012). UKP: Computing Semantic Textual Similarity by Combining Multiple Content Similarity Measures. https://aclanthology.org/S12-1059/
5. Bogdanova, dos Santos, Barbosa, Zadrozny (2015). Detecting Semantically Equivalent Questions in Online User Forums. https://aclanthology.org/K15-1013/
6. UH-PRHLT at SemEval-2016 Task 3: Combining Lexical and Semantic-based Features for Community Question Answering. https://arxiv.org/abs/1807.11584

## Left for a second round
common prefixes [1], skip-gram and content-word overlap [3], noun overlap [6], same first word (question word), named entity
overlap [3], type-token ratio [4]. They had less effect or need tagging; add them only if the first round shows a gap.

## What happens to the list
* Drop exact and near copies (correlation above 0.95) and keep the simpler one.
* Look at each family: how the values differ between duplicates and non-duplicates, and how much a model gains from it.
* Keep a final set and write down why each family stays or goes.

What was done (notebook `traditional_features`, tuning pairs): 6 pairs of features have a correlation above 0.95, for example
jaccard and common_share, and fuzzy_qratio and levenshtein_norm. None is an exact copy, so all 28 were kept and the 0.95 rule
above was not applied.
