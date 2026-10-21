# Preprocessing: what the literature says (read 2026-10-21)

Purpose: decide what to do to the text before each kind of input (encoder, GloVe, traditional features) instead of one cleaning
for everything. "Checked" means I opened the page; "snippet" means I only saw a search summary and should verify before quoting.

## Transformer encoders (SBERT / MiniLM)

* The model card for `all-MiniLM-L6-v2` gives no cleaning steps. Input longer than 256 word pieces is truncated (training used 128);
  the only post-step is L2 normalisation of the embedding. The base model is `nreimers/MiniLM-L6-H384-uncased`. Quora duplicate
  triplets (103,663) are one of the ~1 billion training pairs. Checked: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
* Classification with fine-tuned transformers: stopword removal, stemming and lemmatisation did not help much, stemming tended to hurt
  (a 2023 technical study over eight models; a 2022 IPSJ/IEICE paper on BERT document classification found no gain from removing
  stopwords; a suicide-content tweet study found stopword removal and lemmatisation lowered BERT scores). Snippets only, see the
  search results for the listed titles; not specific to sentence similarity.
* Counter-evidence: Siino, Tinnirello, La Cascia, "Is text preprocessing still worth the time? A comparative survey on the influence
  of popular preprocessing methods on Transformers and traditional classifiers", Information Systems (2024). Nine models, four
  datasets; the right preprocessing can change accuracy a lot, and the best choice depends on task and model. Abstract-level
  snippet only (the PDF returned 403): https://iris.unipa.it/handle/10447/622163
* Nothing found that tests stopword removal on SBERT-style similarity directly. So for SBERT, "feed raw text" is the default
  convention and not a measured result. I can measure it myself (raw vs thesis-cleaned text, same classifier).

## Negation and word-level cues

* Sentence encoders are not equally sensitive to negation, and it depends on training data: models fine-tuned only on
  question-answer pairs are insensitive to negation; NLI-trained ones are sensitive because a negated sentence is a hard negative.
  HEROS paper: https://arxiv.org/pdf/2306.05083 (snippet).
* Universal embedding models give a sentence and its negation similarity 0.82-0.89 (gte, bge): https://arxiv.org/abs/2504.00584 (snippet).
* A duplicate-question paper for e-learning adds an explicit check that negation constructions occur in both questions, because
  questions that differ only by a negation have different answers: https://arxiv.org/pdf/2301.05150 (snippet).
* Consequence for us: removing "not" (the thesis' stopword list does) deletes exactly the signal that separates such pairs, and it
  is also what a traditional negation feature could add on top of an encoder. Worth its own check.

## Static word vectors (GloVe)

* The pretrained 6B vectors are trained on Wikipedia 2014 + Gigaword 5, 400K vocabulary, **uncased**, 50/100/200/300 d. Checked:
  https://nlp.stanford.edu/projects/glove/ . The page does not name the tokeniser, so lowercase + word tokenisation is the sensible
  input; I did not verify more.
* A sentence vector = average of word vectors and cosine, which ignores word order (STS benchmark papers call it a baseline, e.g.
  SemEval-2017 Task 1: https://arxiv.org/pdf/1708.00055 , snippet).
* Stopword removal had little effect on the semantic-similarity task in one context-window study (https://arxiv.org/pdf/1704.05781,
  snippet); no study found on negation with averaged GloVe.
* word2vec itself drops frequent words during training (subsampling), which is why very common words contribute little to its
  vectors anyway (Mikolov et al. 2013; described in several tutorials, snippet).

## Quora Question Pairs specifically

* Papers on QQP differ: some remove stopwords before feature extraction (reported 86.09% neural network, 81.69% random forest),
  one CNN paper deliberately keeps them because they carry meaning. None compares the same model with and without removal, so the
  reported accuracies say nothing about the effect of the step. Snippets: https://arxiv.org/pdf/2006.04513 ,
  https://www.nijotech.com/index.php/nijotech/article/view/6109
* Question words were not discussed in anything I found.

## What this means for the study (to confirm in the notebooks)

| Input | Plan | Evidence level |
|---|---|---|
| SBERT / MiniLM | raw text, only whitespace stripped | convention, not tested on QQP |
| GloVe | lowercase + word tokens, no stopword removal | weak; test both |
| Traditional features | decide per feature after looking at it; keep negations and question words available | reasoned, needs a check |

Open checks to run ourselves: (1) SBERT on raw vs thesis-cleaned text; (2) overlap features with vs without stopwords;
(3) does a negation/number feature add anything beyond SBERT.

## Decisions after looking at the tuning pairs (2026-10-22, notebook `preprocessing_check`)

What the data showed: text is clean (98.7% end with "?", 1% non-ASCII, mostly curly quotes); stopword list covers 49% of
tokens and includes "not", "no" and all question words; 7.3% of questions have a negation word but only 2.3% the word "not";
removing stopwords makes 289 extra pairs identical, 28% of them non-duplicates.

Shared first step for everything: `strip()` whitespace. Nothing else is applied to the raw text itself.

| Consumer | What is done to the text | Reason |
|---|---|---|
| SBERT, raw MiniLM | nothing beyond strip: case, punctuation, stopwords, curly quotes stay | They read the whole sentence; the model card gives no cleaning; stopword removal would delete negations and question words. Whether raw beats cleaned is still an open check (done in the encoder notebook). |
| GloVe | curly quotes to straight, lowercase, our word splitter; no stopword removal | Vectors are uncased and looked up word by word. Stopwords kept because of the negation finding; a with/without check comes later. How well our tokens match the GloVe vocabulary is not checked yet. |
| Word-overlap features (common words, Jaccard, n-grams, weighted overlap, TF-IDF cosine) | curly quotes to straight, lowercase, our word splitter; the "no stopword" variants remove the NLTK list | Words are the unit these features count. Both variants are kept because the question is open. |
| Fuzzy, edit and substring features | curly quotes to straight, lowercase, otherwise the raw characters | They work on character strings, so no tokenising and no stopword removal. |
| Length features | characters from the stripped raw text; words from our splitter | |
| Cue features | negation and digits from our word lists before any stopword removal; capitalised words from the raw text, skipping each question's first word | The stopword list contains "not". Capitals are mostly sentence starts. |

Our word splitter: normalise curly quotes, lowercase, then `\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?`
(numbers kept whole, contractions kept whole, everything else is a separator).

Negation words used for the cue: not, no, never, nor, cannot, without, and any word ending in n't. This is wider than the
paper's plain "not" (Sharma et al.), because plain "not" is only a third of the cases.
