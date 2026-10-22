# Research on the text forms (2026-10-22)

What the literature says about the choices behind the four text forms (raw, tokens, tokens without stopwords, joined) and
the encoder steps. Facts only; no decision in this file. "Read" = full text read, "summary" = search summary only.

## 1. Lowercasing and punctuation before overlap features
* TakeLab (Šarić et al. 2012): punctuation removed and words lowercased before n-gram overlap; also hyphens and slashes
  removed, Penn Treebank tokenizer. https://aclanthology.org/S12-1060/ (read)
* Sharma et al. 2019: punctuation removed from the questions before the tree-model features, "as we found it improved the
  results". https://arxiv.org/abs/1907.01041 (read)
* Bogdanova et al. 2015: all tokens lowercased in preprocessing. https://aclanthology.org/K15-1013/ (read, one sentence)
* Matches our "tokens" form.

## 2. Contractions and negation
* TakeLab's simple system replaces the tokens n't and 'm with "not" and "am" after tokenising (read). So n't is treated as
  a negation by them too.
* Our splitter keeps "don't" whole and detects negation from the n't ending. For the negation cue this gives the same
  result. For word overlap, "don't" and "do not" do not match in our tokens. Not measured.

## 3. Stopwords
* Used in both versions in the papers: Sharma has common-word counts with and without stopwords (read); UKP uses a stopword
  filter for some measures only (read); TakeLab's simple system removes a list of 36 stopwords and says it did not test each
  preprocessing step on its own (read); the Quora case study removes stopwords only for word mover's distance (read).
* Nothman, Qin, Yurchak (2018), 52 stop lists in software packages: lists are inconsistent, include surprising words and
  often do not fit the tokenizer they ship with (examples: "hasn't" listed but not "hadn't"; enclitics like "ve" left out).
  https://aclanthology.org/W18-2502/ (read, abstract and introduction). They do not discuss the NLTK list in particular in
  what I read.
* Matches our plan to keep both versions.

## 4. Stemming and lemmatising
* UKP lemmatised the texts with TreeTagger before computing measures (read). TakeLab works with lemmas for content-word
  overlap (read). Sharma has a feature "common lowercased words after stemming" (read).
* I found no English duplicate-question study that isolates the effect of stemming or lemmatising (search, nothing direct).
  One Arabic study found gains of up to about 7% on similarity but some stemmers made it worse (summary:
  https://peerj.com/articles/cs-530).
* Our plan has no stemming or lemmatising at all. Surface words only ("learn" and "learning" do not match).

## 5. GloVe text
* Pennington, Socher, Manning (2014): the 6B corpora were tokenised and lowercased with the Stanford tokenizer, vocabulary =
  400,000 most frequent words. https://aclanthology.org/D14-1162/ (read)
* The tokenizer is not described further there. If it splits contractions Penn Treebank style, words like "don't" may be
  missing from the vocabulary. Not checked; to be counted in the encoder notebook.

## 6. Pooling
* SBERT paper: default pooling is MEAN. Ablation (Table 6), STS benchmark, Spearman: MEAN 87.44, CLS 86.62, MAX 69.92;
  trained on NLI with the classification objective: 80.78, 79.80, 79.07. https://arxiv.org/abs/1908.10084 (read)

## 7. Pair vector recipe (relevant to the "full vector")
* Same paper, Table 6, concatenation with MEAN pooling, NLI, classifier on top: (u, v) 66.04; (|u−v|) 69.78; (u*v) 70.54;
  (|u−v|, u*v) 78.37; (u, v, u*v) 77.44; (u, v, |u−v|) 80.78; (u, v, |u−v|, u*v) 80.44. They write that |u−v| is the most
  important part and that adding u*v decreased performance in their setup.
* That setup is a neural net trained on NLI, not trees on duplicate questions, so it does not settle our recipe
  [|u−v|, u*v, cosine].

## 8. Not found
* No study on QQP or similar that compares the same model with and without lowercasing, stopword removal or stemming.
  So these choices rest on convention and on our own checks.
