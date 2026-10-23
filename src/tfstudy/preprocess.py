"""Text forms of a question. The rules and the reasons are in notes/preprocessing.md."""
import re

import pandas as pd

# numbers stay whole (1,00,000 / 3.5), words keep an inner apostrophe, everything else is a gap
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[A-Za-z]+(?:'[A-Za-z]+)?")


def quotes(text):
    """Curly quotes to straight ones."""
    return (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"'))


def join_pieces(text):
    """John 's -> John's, does n't -> doesn't, wouldn 't -> wouldn't, I 'm -> I'm: remove the space before a split-off contraction piece.
    Only 's 'm 're 've 'll 'd, n't and 't after an n are touched, so a space before an opening quote stays, and so does a quoted letter like 's'."""
    return re.sub(r"(?<=n)\s+(?='t\b(?!'))|\s+(?=(?:'(?:s|m|re|ve|ll|d)|n't)\b(?!'))", "", text)


def expand(text):
    """don't -> do not, I'm -> I am, what's -> what is, india's -> india. 'd is left alone."""
    def cap(m, new):
        """The replacement, with a capital if the matched word had one."""
        return new.capitalize() if m.group(0)[0].isupper() else new

    for old, new in [("won't", "will not"), ("can't", "can not"), ("shan't", "shall not"), ("ain't", "is not")]:
        text = re.sub(rf"\b{old}\b", lambda m, new=new: cap(m, new), text, flags=re.I)
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text, flags=re.I)
    for ending, word in [("m", "am"), ("re", "are"), ("ve", "have"), ("ll", "will")]:
        text = re.sub(rf"'{ending}\b", f" {word}", text, flags=re.I)
    text = re.sub(r"\b(what|who|it|that|there|he|she|here)'s\b", r"\1 is", text, flags=re.I)
    text = re.sub(r"\b([a-z]+)'s\b", r"\1", text, flags=re.I)
    return text


def cased_tokens(question):
    """Words of the question with the original capitals (the lemmatiser needs them)."""
    return TOKEN.findall(expand(join_pieces(quotes(question.strip()))))


def tokens(question):
    """Lowercase words of the question."""
    return [w.lower() for w in cased_tokens(question)]


def load_stopwords():
    """The 198 NLTK English stopwords."""
    import nltk
    from nltk.corpus import stopwords
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def load_spacy(gpu=True):
    """spaCy transformer model, tagger and lemmatiser only."""
    import spacy
    if gpu:
        spacy.require_gpu()
    return spacy.load("en_core_web_trf", exclude=["parser", "ner"])


def lemmas(questions, nlp, batch_size=128):
    """Lowercase lemma list for each question, same length as its token list."""
    from spacy.tokens import Doc
    questions = [q for q in questions if cased_tokens(q)]
    docs = (Doc(nlp.vocab, words=cased_tokens(q)) for q in questions)
    return {q: [t.lemma_.lower() for t in d] for q, d in zip(questions, nlp.pipe(docs, batch_size=batch_size))}


def make_forms(questions, nlp, stop):
    """One row per different question: tokens, lemmas, their stopword-free versions, and the joined string."""
    questions = pd.unique(pd.Series(questions).str.strip())
    lemma_of = lemmas(questions, nlp)
    rows = []
    for q in questions:
        toks = tokens(q)
        lem = lemma_of.get(q, [])
        assert len(lem) == len(toks), q
        rows.append({"raw": q, "tokens": toks, "tokens_nostop": [w for w in toks if w not in stop],
                     "lemmas": lem, "lemmas_nostop": [l for w, l in zip(toks, lem) if w not in stop],
                     "joined": " ".join(toks)})
    return pd.DataFrame(rows)
