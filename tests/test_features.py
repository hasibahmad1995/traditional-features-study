import math

import pandas as pd

from tfstudy.features import FEATURES, WordStats, make_features
from tfstudy.preprocess import tokens

STOP = {"is", "it", "the", "a", "to", "of", "how", "do", "i", "not"}


def forms_of(questions):
    """Text forms by hand, without spaCy: the lemmas are just the tokens."""
    rows = []
    for q in questions:
        t = tokens(q)
        rows.append({"raw": q, "tokens": t, "lemmas": t, "tokens_nostop": [w for w in t if w not in STOP],
                     "lemmas_nostop": [w for w in t if w not in STOP], "joined": " ".join(t)})
    return pd.DataFrame(rows)


def run(q1, q2, train=None):
    """The 28 features of one pair, with word counts from `train` (default: the pair itself)."""
    f1, f2 = forms_of([q1]), forms_of([q2])
    stats = WordStats(forms_of(train or [q1, q2]).lemmas)
    return make_features(f1, f2, stats).iloc[0]


def test_28_features():
    """28 different names, in the order of FEATURES."""
    assert len(FEATURES) == 28 and len(set(FEATURES)) == 28
    assert list(run("Is it safe?", "Is it safe?").index) == FEATURES


def test_identical():
    """The same question twice gives the top value on every similarity feature."""
    f = run("How do I learn Python?", "How do I learn Python?")
    assert f.jaccard == 1 and f.common_share == 1 and f.same_last_word == 1
    assert f.fuzzy_qratio == 100 and f.levenshtein_norm == 1 and f.longest_common_substring == 1
    assert f.negation_in_one == 0 and f.chars_diff == 0


def test_negation():
    """"not" in only one question, and in both."""
    f = run("Is it safe?", "Is it not safe?")
    assert f.negation_in_one == 1 and f.negation_in_both == 0
    g = run("Is it not safe?", "Why is it not safe?")
    assert g.negation_in_one == 0 and g.negation_in_both == 1


def test_numbers():
    """Different numbers, the same number, and no numbers."""
    a = run("Earn 20,000 Rs in India?", "Earn 1,00,000 Rs in India?")
    assert a.same_number == 0 and a.numbers_differ == 1
    b = run("Learn Python in 30 days", "Can I learn Python in 30 days?")
    assert b.same_number == 1 and b.numbers_differ == 0
    c = run("Learn Python", "Learn Java")
    assert c.same_number == 0 and c.numbers_differ == 0


def test_empty():
    """Nothing left after stopword removal gives 0, not an error."""
    f = run("Is it the?", "How do I?")
    assert f.jaccard_nostop == 0 and f.common_share_nostop == 0 and f.common_words_nostop == 0


def test_unseen_word():
    """A word never seen in training still has a weight."""
    stats = WordStats(forms_of(["learn python", "learn java"]).lemmas)
    assert stats.ic("zebra") == math.log((stats.total + 1) / 1)


def test_no_leak():
    """Test questions do not change what WordStats learned, and their new words are not in it."""
    train = ["learn python today", "learn java today"]
    stats = WordStats(forms_of(train).lemmas)
    counts, total = dict(stats.counts), stats.total
    test = forms_of(["learn rust now", "learn go now"])
    make_features(test.iloc[:1], test.iloc[1:], stats)
    assert dict(stats.counts) == counts and stats.total == total
    assert stats.counts.get("rust", 0) == 0 and "rust" not in stats.tfidf.vocabulary_
