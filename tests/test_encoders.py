import numpy as np

from tfstudy.encoders import average, unit


def test_unit_gives_length_one_and_keeps_zero_rows():
    M = unit(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(M[0], [0.6, 0.8]) and np.allclose(M[1], [0.0, 0.0])


def test_average_skips_unknown_words():
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 1.0], dtype=np.float32)}
    out = average([["a", "b", "zzz"]], vectors, 2)
    assert np.allclose(out[0], [2 ** -0.5, 2 ** -0.5])


def test_question_with_no_known_word_gets_a_zero_vector():
    out = average([["zzz"], []], {"a": np.ones(3, dtype=np.float32)}, 3)
    assert not out.any()


def test_average_does_not_depend_on_other_questions():
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 2.0], dtype=np.float32)}
    alone = average([["a", "b"]], vectors, 2)
    together = average([["b"], ["a", "b"], ["a"]], vectors, 2)
    assert np.allclose(alone[0], together[1])
