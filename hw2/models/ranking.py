from collections import defaultdict

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from models.i2i import PAIR_FEATURES


ATTRACTION_FEATURES = PAIR_FEATURES + ["relevance"]
USER_FEATURES = [
    "relevance_max", "relevance_mean", "attraction_max", "attraction_mean",
    "embedding_cosine_max", "anchor_count", "log_candidate_likes", "log_history_size",
]


def fit_boosting(frame, features, label, seed, iterations, threads):
    if frame.empty or frame[label].nunique() != 2:
        raise ValueError(f"Для {label} необходимы наблюдения обоих классов.")
    model = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.08, random_seed=seed,
        thread_count=threads, verbose=False, allow_writing_files=False,
    )
    return model.fit(frame[features], frame[label])


def fit_relevance(pairs, catalog_size, seed, iterations, threads):
    a, b = pairs["anchor"].to_numpy(dtype=np.int64), pairs["item"].to_numpy(dtype=np.int64)
    pair_keys = np.minimum(a, b) * catalog_size + np.maximum(a, b)
    _, key_indices = np.unique(pair_keys, return_inverse=True)
    partition = np.random.default_rng(seed).choice(3, key_indices.max() + 1, p=[0.6, 0.2, 0.2])
    pairs["pair_split"] = partition[key_indices]
    labelled = pairs["both_have_text"]
    train = labelled & (pairs["pair_split"] == 0)
    validation = labelled & (pairs["pair_split"] == 1)
    lex_cut = max(0.02, float(pairs.loc[train, "lexical_teacher"].quantile(0.65)))
    lsa_cut = max(0.15, float(pairs.loc[train, "lsa_teacher"].quantile(0.65)))
    linked = (pairs["lexical_teacher"] >= lex_cut) & (pairs["lsa_teacher"] >= lsa_cut)
    pairs["linked"] = np.where(labelled, linked.astype(np.int8), -1)

    model = fit_boosting(pairs.loc[train], PAIR_FEATURES, "linked", seed, iterations, threads)
    pairs["relevance"] = model.predict_proba(pairs[PAIR_FEATURES])[:, 1].astype(np.float32)
    precision, recall, thresholds = precision_recall_curve(
        pairs.loc[validation, "linked"], pairs.loc[validation, "relevance"],
    )
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    pairs["kept"] = pairs["relevance"] >= threshold
    return {"TF-IDF": lex_cut, "LSA": lsa_cut, "P(связь)": threshold}


def seed_items(split, lookup, max_anchors):
    return [lookup[item] for item, value in split.history.items() if value == 1 and item in lookup][:max_anchors]


def rated_pairs(splits, anchors, pairs, part):
    """Collect explicitly rated filtered pairs, in contiguous groups (user, anchor)."""
    lists = defaultdict(list)
    for index, anchor, item in pairs[["anchor", "item"]].itertuples(index=True, name=None):
        lists[anchor].append((index, item))
    indices, labels, groups = [], [], []
    group = 0
    for split in splits:
        observed = getattr(split, part)
        if not observed:
            continue
        for anchor in anchors[split.user]:
            for index, item in lists.get(anchor, ()):
                if item in observed:
                    indices.append(index)
                    labels.append(observed[item])
                    groups.append(group)
            group += 1
    if not indices:
        raise ValueError(f"У отложенных оценок ({part}) нет пересечений с отфильтрованными парами.")
    selected = pairs.loc[indices, ["anchor", "item", *ATTRACTION_FEATURES]].reset_index(drop=True)
    selected["rating"] = np.asarray(labels, dtype=np.int8)
    selected["group"] = np.asarray(groups, dtype=np.int32)
    return selected


def compact_lists(pairs, columns):
    lists = defaultdict(list)
    for anchor, *values in pairs[["anchor", "item", *columns]].itertuples(index=False, name=None):
        lists[anchor].append(tuple(values))
    return lists


def candidate_order(lists, seeds, seen, limit):
    scores = {}
    for anchor in seeds:
        for item, score in lists.get(anchor, ()):
            if item not in seen:
                scores[item] = max(scores.get(item, 0), score)
    return sorted(scores, key=lambda item: (-scores[item], item))[:limit]


def user_features(lists, seeds, seen, history_size, limit):
    per_item = defaultdict(list)
    for anchor in seeds:
        for item, relevance, attraction, cosine, popularity in lists.get(anchor, ()):
            if item not in seen:
                per_item[item].append((relevance, attraction, cosine, popularity))
    items = sorted(per_item, key=lambda item: (-max(row[0] for row in per_item[item]), item))[:limit]
    log_history_size = np.log1p(history_size)
    for item in items:
        relevance, attraction, cosine, popularity = zip(*per_item[item])
        count = len(relevance)
        yield (item, max(relevance), sum(relevance) / count,
               max(attraction), sum(attraction) / count, max(cosine), count,
               popularity[0], log_history_size)
