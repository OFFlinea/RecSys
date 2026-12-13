from collections import Counter
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from models.lightgcn import fit_item_embeddings


PAIR_FEATURES = [
    "embedding_cosine", "embedding_rank", "common_likes", "cosine_users", "log_anchor_likes",
    "log_candidate_likes", "candidate_like_rate", "title_jaccard", "both_have_text",
]


def make_catalog(history, limit):
    likes = Counter(item for ratings in history for item, value in ratings.items() if value == 1)
    return sorted(likes, key=lambda item: (-likes[item], item))[:limit]


def build_pairs(history, catalog, depth, *, factors, layers, epochs, batch_size, seed, block_size=128):
    """Generate i2i neighbors from cosine similarity of LightGCN item embeddings."""
    lookup = {item: idx for idx, item in enumerate(catalog)}
    if len(catalog) < 2:
        raise ValueError("Для i2i-поиска нужны как минимум два объекта каталога.")
    positive_rows, positive_cols = [], []
    negative_rows, negative_cols = [], []
    observations = np.zeros(len(catalog), dtype=np.int32)
    for user, ratings in enumerate(history):
        for item, value in ratings.items():
            if item not in lookup:
                continue
            col = lookup[item]
            observations[col] += 1
            if value == 1:
                positive_rows.append(user)
                positive_cols.append(col)
            else:
                negative_rows.append(user)
                negative_cols.append(col)
    shape = (len(history), len(catalog))
    likes = sparse.csr_matrix(
        (np.ones(len(positive_rows), dtype=np.float32), (positive_rows, positive_cols)), shape=shape,
    )
    dislikes = sparse.csr_matrix(
        (np.ones(len(negative_rows), dtype=np.int8), (negative_rows, negative_cols)), shape=shape,
    )
    vectors, losses = fit_item_embeddings(
        likes, dislikes, factors=factors, layers=layers, epochs=epochs, batch_size=batch_size, seed=seed,
    )
    like_counts = np.asarray(likes.sum(axis=0)).ravel()
    item_user = likes.T.tocsr()
    parts = []
    depth = min(depth, len(catalog) - 1)
    for start in range(0, len(catalog), block_size):
        stop = min(start + block_size, len(catalog))
        local_rows = np.arange(stop - start)
        anchors = local_rows + start
        scores = vectors[start:stop] @ vectors.T
        scores[local_rows, anchors] = -np.inf
        candidates = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
        values = scores[local_rows[:, None], candidates]
        order = np.lexsort((candidates, -values), axis=1)
        candidates = candidates[local_rows[:, None], order].ravel().astype(np.int32)
        values = values[local_rows[:, None], order].ravel()
        repeated = np.repeat(anchors, depth).astype(np.int32)
        overlap = item_user[start:stop] @ likes
        common = np.asarray(overlap[np.repeat(local_rows, depth), candidates]).ravel()
        parts.append(pd.DataFrame({
            "anchor": repeated,
            "item": candidates,
            "embedding_cosine": values,
            "embedding_rank": np.tile(np.arange(1, depth + 1, dtype=np.int16), len(anchors)),
            "common_likes": common,
            "cosine_users": common / np.sqrt(like_counts[repeated] * like_counts[candidates]),
            "log_anchor_likes": np.log1p(like_counts[repeated]),
            "log_candidate_likes": np.log1p(like_counts[candidates]),
            "candidate_like_rate": (like_counts[candidates] + 2) / (observations[candidates] + 4),
        }))
    return pd.concat(parts, ignore_index=True), lookup, losses


def text_features(pairs, metadata, seed):
    """Attach student features and independent lexical/LSA teacher scores."""
    left = pairs["anchor"].to_numpy()
    right = pairs["item"].to_numpy()
    tokens = [set(re.findall(r"\w{2,}", title.lower())) for title in metadata["title"]]
    pairs["title_jaccard"] = np.fromiter(
        (len(tokens[a] & tokens[b]) / max(1, len(tokens[a] | tokens[b])) for a, b in zip(left, right)),
        dtype=np.float32, count=len(pairs),
    )
    texts = metadata["text"].tolist()
    has_text = metadata["text"].str.contains(r"\w{2,}", regex=True).to_numpy()
    pairs["both_have_text"] = has_text[left] & has_text[right]
    lexical = TfidfVectorizer(ngram_range=(1, 2), max_features=70_000, dtype=np.float32)
    words = lexical.fit_transform(texts)
    characters = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50_000, dtype=np.float32,
    ).fit_transform(texts)
    dimensions = min(96, characters.shape[0] - 1, characters.shape[1] - 1)
    if dimensions < 2:
        raise ValueError("Недостаточно текстов для обучения LSA-энкодера.")
    embeddings = normalize(TruncatedSVD(dimensions, n_iter=5, random_state=seed).fit_transform(characters))

    word_scores = np.empty(len(pairs), dtype=np.float32)
    text_scores = np.empty_like(word_scores)
    for start in range(0, len(pairs), 20_000):
        batch = slice(start, start + 20_000)
        a, b = left[batch], right[batch]
        word_scores[batch] = np.asarray(words[a].multiply(words[b]).sum(axis=1)).ravel()
        text_scores[batch] = np.einsum("ij,ij->i", embeddings[a], embeddings[b])
    pairs["lexical_teacher"] = word_scores
    pairs["lsa_teacher"] = text_scores
    return pairs
