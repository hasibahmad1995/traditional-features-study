from tfstudy.preprocess import cased_tokens, expand, load_stopwords, quotes, tokens


def test_quotes():
    """Curly quotes become straight ones."""
    assert quotes("What’s “new”") == "What's \"new\""


def test_not():
    """n't becomes "not"; won't and can't have their own forms."""
    assert cased_tokens("Why don't they teach Python?") == ["Why", "do", "not", "they", "teach", "Python"]
    assert tokens("Won't it work? I can't say") == ["will", "not", "it", "work", "i", "can", "not", "say"]


def test_endings():
    """'m, 're, 've and 'll are expanded."""
    assert tokens("I'm sure you're right, we've won and they'll come") == \
        ["i", "am", "sure", "you", "are", "right", "we", "have", "won", "and", "they", "will", "come"]


def test_s():
    """'s becomes "is" after a few words and is dropped after any other word."""
    assert tokens("What's it? It's India's best") == ["what", "is", "it", "it", "is", "india", "best"]


def test_d():
    """'d is left alone: it can be would, had or did."""
    assert tokens("How'd you do that?") == ["how'd", "you", "do", "that"]


def test_numbers():
    """Numbers stay whole."""
    assert tokens("Earn 1,00,000 Rs or 3.5 lakh?") == ["earn", "1,00,000", "rs", "or", "3.5", "lakh"]


def test_case():
    """The original capitals are kept for the lemmatiser."""
    assert cased_tokens("I like Python") == ["I", "like", "Python"]


def test_stopwords():
    """The list is the 198 NLTK words and it contains not and the question words."""
    stop = load_stopwords()
    assert {"not", "no", "what", "how"} <= stop
    assert len(stop) == 198


def test_expand():
    """Text without contractions is not changed."""
    assert expand("plain words only") == "plain words only"
