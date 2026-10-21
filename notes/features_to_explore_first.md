# Hand-crafted features to explore first

Written 2026-10-22. This is the starting list, not the final set. Numbers in brackets point to the papers in
`traditional_features_survey.md` (1 Sharma, 2 Quora case study, 3 TakeLab, 4 UKP, 5 Bogdanova, 6 UH-PRHLT).

Rules for exploring them:
* Explore and choose on the 6,000 tuning pairs only. The 30,000 evaluation pairs are not touched until the final runs.
* Anything learned from data (word frequencies for idf) is computed on training data only.
* Word features use lowercased text with punctuation removed. Capitalised-word and fuzzy features use the original text.
* The stopword list contains "not", so negation cues are computed before any stopword removal.

## Length (7)
1. chars in q1
2. chars in q2
3. absolute difference in chars [1, 2, 3]
4. words in q1
5. words in q2
6. absolute difference in words [2, 3]
7. length ratio, shorter / longer in chars [1]

## Common words (7)
8. number of distinct words in both questions [1, 2]
9. 8 divided by the word count of the longer question [1]
10. Jaccard of the word sets [4, 5]
11. harmonic-mean overlap (share of q1 covered by q2 and the reverse, combined) [3]
12. 8 without stopwords [1]
13. 9 without stopwords [1]
14. 10 without stopwords [4]

## N-grams (2)
15. Jaccard of word bigrams [4, 5, 6]
16. Jaccard of word trigrams [4, 5, 6]

## Weighted overlap (1)
17. overlap with each word weighted by inverse frequency (idf from training data) [3]

## Fuzzy string scores (4)
18. QRatio [2]
19. partial ratio [2]
20. token sort ratio [2]
21. token set ratio [2]

## Edit and substring (2)
22. normalised Levenshtein distance [4]
23. longest common substring divided by the shorter question's length [4]

## Lexical cosine (1)
24. TF-IDF cosine on words (idf from training data) [6]

## Cues (6)
25. "not" in exactly one of the two questions [1]
26. "not" in both [1]
27. same digit or number appears in both [1, 3]
28. numbers present in both but different [3]
29. same last word [1]
30. number of shared capitalised words [1, 3]

30 candidates. The thesis had 14 (length, common words, fuzzy; one of them an exact copy of another).

## Left for a second round
common prefixes (1), skip-gram and content-word overlap (3), noun overlap (6), same first word (question word), named entity
overlap (3), type-token ratio (4). They had less effect or need tagging; add them only if the first round shows a gap.

## What happens to the list
* Drop exact and near copies (correlation above 0.95) and keep the simpler one.
* Look at each family: how the values differ between duplicates and non-duplicates, and how much a model gains from it.
* Keep a final set and write down why each family stays or goes.
