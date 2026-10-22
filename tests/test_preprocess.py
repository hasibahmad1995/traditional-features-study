from tfstudy.preprocess import cased_tokens, expand, join_pieces, load_stopwords, quotes, tokens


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


def test_join_pieces():
    """A space before a split-off contraction piece is removed; an opening quote keeps its space."""
    assert join_pieces("John 's car , I 'm sure , we 've won") == "John's car , I'm sure , we've won"
    assert join_pieces("They do n't know , ca n't say , wo n't go") == "They don't know , can't say , won't go"
    assert join_pieces("he wouldn 't go , it 's a 't ' x") == "he wouldn't go , it's a 't ' x"
    assert join_pieces("He said 'hello' and 'save' it") == "He said 'hello' and 'save' it"
    assert join_pieces("a soft 's' sound") == "a soft 's' sound"


def test_spaced_pieces_give_the_same_words():
    """The spaced spelling gives the same words as the normal spelling."""
    assert tokens("It 's here , and John 's car , I 'm sure") == tokens("It's here, and John's car, I'm sure")
    assert tokens("They do n't know , ca n't say , wo n't go") == tokens("They don't know, can't say, won't go")


def test_join_pieces_changes_nothing_twice():
    """Running it a second time changes nothing."""
    once = join_pieces("John 's car , I 'm sure")
    assert join_pieces(once) == once
