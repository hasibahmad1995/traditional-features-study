"""The 28 hand-crafted features of a question pair (list and sources in notes/features_to_explore_first.md).

Two features need word counts (weighted_overlap, tfidf_cosine). The counts are learned by WordStats from the questions
it is given, so give it training questions only; test pairs only go through make_features.
"""
import collections
import difflib
import math

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

# cue words of the two negation features; n't has already become "not" in the preprocessing
NEGATION = {"not", "no", "never", "nor", "cannot", "without"}
LIST_COLUMNS = ["tokens", "tokens_nostop", "lemmas", "lemmas_nostop"]

FEATURES = [
    "chars_q1", "chars_q2", "chars_diff", "words_q1", "words_q2", "words_diff", "length_ratio",
    "common_words", "common_share", "jaccard", "common_words_nostop", "common_share_nostop", "jaccard_nostop",
    "bigram_jaccard", "trigram_jaccard", "weighted_overlap",
    "fuzzy_qratio", "fuzzy_partial", "fuzzy_token_sort", "fuzzy_token_set", "levenshtein_norm", "longest_common_substring",
    "tfidf_cosine", "negation_in_one", "negation_in_both", "same_number", "numbers_differ", "same_last_word",
]


def ratio(a, b):
    """a / b, and 0 when b is 0."""
    return a / b if b else 0.0


def jaccard(a, b):
    """Shared items divided by all different items."""
    a, b = set(a), set(b)
    return ratio(len(a & b), len(a | b))


def ngrams(words, n):
    """Consecutive groups of n words."""
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def common_share(a, b):
    """Shared words divided by the word count of the longer question."""
    return ratio(len(set(a) & set(b)), max(len(a), len(b)))


def numbers(tokens):
    """The number tokens of a question."""
    return {w for w in tokens if w[0].isdigit()}


def lc_substring(a, b):
    """Longest run of characters in both strings, divided by the shorter string's length."""
    if not a or not b:
        return 0.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size / min(len(a), len(b))


def _same(x):
    """Returns its input. TfidfVectorizer gets it as tokenizer and preprocessor, because the lemma lists are already words."""
    return x


class WordStats:
    """Word counts and TF-IDF weights, learned from the lemma lists it is given (training questions only)."""

    def __init__(self, lemma_lists):
        """Counts every lemma and fits the TF-IDF weights on the given lists."""
        lists = [list(x) for x in lemma_lists]
        self.counts = collections.Counter(w for words in lists for w in words)
        self.total = sum(self.counts.values())
        self.tfidf = TfidfVectorizer(tokenizer=_same, preprocessor=_same, lowercase=False, token_pattern=None).fit(lists)

    def ic(self, word):
        """Rare words weigh more. The +1 keeps a word never seen in training defined."""
        return math.log((self.total + 1) / (self.counts.get(word, 0) + 1))

    def weighted_overlap(self, a, b):
        """Shared weight over the weight of each question, both ways, combined as a harmonic mean."""
        sa, sb = set(a), set(b)
        shared = sum(self.ic(w) for w in sa & sb)
        p, q = ratio(shared, sum(self.ic(w) for w in sa)), ratio(shared, sum(self.ic(w) for w in sb))
        return ratio(2 * p * q, p + q)

    def tfidf_cosine(self, lists_a, lists_b):
        """Cosine of the TF-IDF vectors, one value per pair."""
        A, B = self.tfidf.transform(lists_a), self.tfidf.transform(lists_b)
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()


def lookup(forms, questions):
    """The row of the text forms table for each question, in the order of `questions`, lists as plain lists."""
    f = forms.set_index("raw").loc[pd.Series(list(questions)).str.strip()].reset_index()
    for c in LIST_COLUMNS:
        f[c] = f[c].map(list)
    return f


def make_features(first, second, stats):
    """28 features for aligned rows of two lookup() tables. Nothing is learned here."""
    tfidf = stats.tfidf_cosine(first.lemmas.tolist(), second.lemmas.tolist())
    rows = []
    for i, (a, b) in enumerate(zip(first.itertuples(), second.itertuples())):
        ca, cb = len(a.raw), len(b.raw)
        na, nb = numbers(a.tokens), numbers(b.tokens)
        ga, gb = any(w in NEGATION for w in a.tokens), any(w in NEGATION for w in b.tokens)
        longest = max(len(a.joined), len(b.joined))
        rows.append([                       # the values follow the order of FEATURES
            ca, cb, abs(ca - cb), len(a.tokens), len(b.tokens), abs(len(a.tokens) - len(b.tokens)), ratio(min(ca, cb), max(ca, cb)),
            len(set(a.lemmas) & set(b.lemmas)), common_share(a.lemmas, b.lemmas), jaccard(a.lemmas, b.lemmas),
            len(set(a.lemmas_nostop) & set(b.lemmas_nostop)), common_share(a.lemmas_nostop, b.lemmas_nostop),
            jaccard(a.lemmas_nostop, b.lemmas_nostop),
            jaccard(ngrams(a.lemmas, 2), ngrams(b.lemmas, 2)), jaccard(ngrams(a.lemmas, 3), ngrams(b.lemmas, 3)),
            stats.weighted_overlap(a.lemmas, b.lemmas),
            fuzz.QRatio(a.joined, b.joined), fuzz.partial_ratio(a.joined, b.joined),
            fuzz.token_sort_ratio(a.joined, b.joined), fuzz.token_set_ratio(a.joined, b.joined),
            Levenshtein.normalized_similarity(a.joined, b.joined) if longest else 0.0,
            lc_substring(a.joined, b.joined),
            tfidf[i], int(ga != gb), int(ga and gb),                              # negation in one / in both
            int(bool(na & nb)), int(bool(na) and bool(nb) and na != nb),          # a shared number / both have numbers, not the same
            int(bool(a.lemmas) and bool(b.lemmas) and a.lemmas[-1] == b.lemmas[-1]),
        ])
    return pd.DataFrame(rows, columns=FEATURES)
