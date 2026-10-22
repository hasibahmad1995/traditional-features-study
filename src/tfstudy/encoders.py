"""Question vectors from SBERT, raw MiniLM and GloVe. The encoders are used as they are: nothing is trained or fitted on our
data, so the same code can be run on training and test questions. Rules are in notes/preprocessing.md."""
import io
import zipfile

import numpy as np

SBERT_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_NAME = "nreimers/MiniLM-L6-H384-uncased"


def unit(M):
    """Rescale every row to length 1. A row of zeros stays zeros."""
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return np.divide(M, n, out=np.zeros_like(M), where=n > 0)


def load_sbert(device="cuda"):
    """SBERT (all-MiniLM-L6-v2)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(SBERT_NAME, device=device)


def load_raw_minilm(device="cuda"):
    """The same network as SBERT before the similarity training, with mean pooling over the word pieces."""
    from sentence_transformers import SentenceTransformer, models
    body = models.Transformer(MINILM_NAME, max_seq_length=256)
    pooling = models.Pooling(body.get_word_embedding_dimension(), pooling_mode="mean")
    return SentenceTransformer(modules=[body, pooling], device=device)


def encode(model, questions, batch_size=256):
    """One vector per question, rescaled to length 1."""
    return unit(model.encode(list(questions), batch_size=batch_size))


def n_pieces(model, questions):
    """Word pieces per question (SBERT cuts at 256)."""
    return np.array([len(x) for x in model.tokenizer(list(questions), add_special_tokens=True)["input_ids"]])


def load_glove(zip_path, dim, needed):
    """Vectors of the words in `needed` from glove.6B.<dim>d.txt inside the zip."""
    vectors = {}
    with zipfile.ZipFile(zip_path) as z, z.open(f"glove.6B.{dim}d.txt") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            word, rest = line.split(" ", 1)
            if word in needed:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    return vectors


def average(token_lists, vectors, dim):
    """Mean of the known word vectors per question, rescaled to length 1. Unknown words are skipped; if none is
    known the vector is zero."""
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, words in enumerate(token_lists):
        known = [vectors[w] for w in words if w in vectors]
        if known:
            out[i] = np.mean(known, axis=0)
    return unit(out)
