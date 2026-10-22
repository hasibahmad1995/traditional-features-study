from tfstudy.preprocess import cased_tokens, expand_contractions, load_stopwords, straight_quotes, tokens


def test_curly_quotes_become_straight():
    assert straight_quotes("What’s “new”") == "What's \"new\""


def test_negative_contractions():
    assert cased_tokens("Why don't they teach Python?") == ["Why", "do", "not", "they", "teach", "Python"]
    assert tokens("Won't it work? I can't say") == ["will", "not", "it", "work", "i", "can", "not", "say"]


def test_other_endings():
    assert tokens("I'm sure you're right, we've won and they'll come") == \
        ["i", "am", "sure", "you", "are", "right", "we", "have", "won", "and", "they", "will", "come"]


def test_s_is_expanded_only_after_a_few_words():
    assert tokens("What's it? It's India's best") == ["what", "is", "it", "it", "is", "india", "best"]


def test_d_is_left_alone():
    assert tokens("How'd you do that?") == ["how'd", "you", "do", "that"]


def test_numbers_stay_whole():
    assert tokens("Earn 1,00,000 Rs or 3.5 lakh?") == ["earn", "1,00,000", "rs", "or", "3.5", "lakh"]


def test_original_case_kept_for_the_lemmatiser():
    assert cased_tokens("I like Python") == ["I", "like", "Python"]


def test_stopword_list_has_not_and_question_words():
    stop = load_stopwords()
    assert {"not", "no", "what", "how"} <= stop
    assert len(stop) == 198


def test_expand_keeps_words_it_does_not_know():
    assert expand_contractions("plain words only") == "plain words only"
