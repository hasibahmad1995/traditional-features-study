import numpy as np

from tfstudy.encoders import average, unit


def test_unit():
    """Rows get length 1; a row of zeros stays zeros."""
    M = unit(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(M[0], [0.6, 0.8]) and np.allclose(M[1], [0.0, 0.0])


def test_average():
    """The mean of the known word vectors; an unknown word is skipped."""
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 1.0], dtype=np.float32)}
    out = average([["a", "b", "zzz"]], vectors, 2)
    assert np.allclose(out[0], [2 ** -0.5, 2 ** -0.5])


def test_zero_vector():
    """A question with no known word gets a zero vector."""
    out = average([["zzz"], []], {"a": np.ones(3, dtype=np.float32)}, 3)
    assert not out.any()


def test_average_alone():
    """A question's vector does not depend on the other questions in the batch."""
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 2.0], dtype=np.float32)}
    alone = average([["a", "b"]], vectors, 2)
    together = average([["b"], ["a", "b"], ["a"]], vectors, 2)
    assert np.allclose(alone[0], together[1])
