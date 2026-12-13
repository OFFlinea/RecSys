from itertools import groupby, islice

import numpy as np
import pandas as pd

from models.ranking import USER_FEATURES, candidate_order, user_features


def discount(k):
    return 1 / np.log2(np.arange(2, k + 2))


def score_lists(predictions, targets, k):
    if not targets:
        raise ValueError("При заданных правилах нет пользователей с допустимыми целями.")
    weights = discount(k)
    recall, ndcg = [], []
    for user, truth in targets.items():
        hits = [item in truth for item in predictions.get(user, ())[:k]]
        recall.append(sum(hits) / len(truth))
        ideal = weights[:min(k, len(truth))].sum()
        ndcg.append(np.dot(hits, weights[:len(hits)]) / ideal)
    return {
        f"NDCG@{k}": float(np.mean(ndcg)), f"Recall@{k}": float(np.mean(recall)),
        "Средняя длина": float(np.mean([min(k, len(predictions.get(user, ()))) for user in targets])),
        "Пустые списки": sum(not predictions.get(user) for user in targets),
    }


def count_targets(ratings, seen, lookup):
    targets = {}
    counts = dict.fromkeys((
        "Пользователи до фильтрации", "Пользователи без положительных оценок",
        "Пользователи с положительными оценками, но без допустимых целей",
        "Пользователи в оценке", "Положительные оценки до фильтрации",
        "Цели вне каталога", "Уже известные цели в каталоге", "Допустимые цели",
    ), 0)
    for user, user_ratings in ratings:
        counts["Пользователи до фильтрации"] += 1
        positives = [item for item, value in user_ratings.items() if value == 1]
        counts["Положительные оценки до фильтрации"] += len(positives)
        if not positives:
            counts["Пользователи без положительных оценок"] += 1
            continue

        in_catalog = {lookup[item] for item in positives if item in lookup}
        truth = in_catalog - seen[user]
        counts["Цели вне каталога"] += len(positives) - len(in_catalog)
        counts["Уже известные цели в каталоге"] += len(in_catalog) - len(truth)
        if truth:
            targets[user] = truth
            counts["Пользователи в оценке"] += 1
            counts["Допустимые цели"] += len(truth)
        else:
            counts["Пользователи с положительными оценками, но без допустимых целей"] += 1
    return targets, pd.Series(counts)


def known_items(ratings, lookup):
    return {lookup[item] for item in ratings if item in lookup}


def catalog_ratings(ratings, lookup):
    return {lookup[item]: value for item, value in ratings.items() if item in lookup}


def score_groups(frame, variants, k=10):
    groups = [(int(label.sum()), len(label)) for _, label in frame.groupby("group")["rating"]]
    positive = sum(likes > 0 for likes, _ in groups)
    mixed = sum(0 < likes < size for likes, size in groups)
    weights = discount(k)
    summaries = []
    for title, score in variants.items():
        ordered = frame.sort_values(["group", score, "item"], ascending=[True, False, True])
        all_values, mixed_values = [], []
        for _, group in ordered.groupby("group", sort=False):
            likes = int(group["rating"].sum())
            if not likes:
                continue
            gains = group["rating"].to_numpy()[:k]
            value = float(np.dot(gains, weights[:len(gains)]) / weights[:min(k, likes)].sum())
            all_values.append(value)
            if likes < len(group):
                mixed_values.append(value)
        summaries.append({
            "Порядок": title, f"NDCG@{k}": np.mean(all_values) if positive else np.nan,
            "Группы с лайком": positive, "Группы всего": len(groups),
            f"NDCG@{k}, оба класса": np.mean(mixed_values) if mixed else np.nan,
            "Группы с обоими классами": mixed,
        })
    return pd.DataFrame.from_records(summaries).set_index("Порядок")


def training_candidates(splits, anchors, lists, lookup, limit):
    rows = []
    for split in splits:
        observed = catalog_ratings(split.attraction, lookup)
        seen = known_items(split.history, lookup)
        features = user_features(lists, anchors[split.user], seen, len(split.history), limit)
        rows.extend((*row, observed[row[0]]) for row in features if row[0] in observed)
    return pd.DataFrame.from_records(rows, columns=["item", *USER_FEATURES, "rating"])


def make_recommendations(sample, anchors, history_sizes, raw, scored, lookup, ranker, limit, k, batch_size=250):
    popular, unfiltered, relevant, attractive, reranked = {}, {}, {}, {}, {}
    attraction_index = 1 + USER_FEATURES.index("attraction_max")
    for start in range(0, len(sample), batch_size):
        batch = sample[start:start + batch_size]
        rows = []
        for record in batch:
            user = record.user
            seen = known_items(record.train, lookup)
            seeds = anchors[user]
            popular[user] = list(islice((item for item in range(len(lookup)) if item not in seen), k))
            unfiltered[user] = candidate_order(raw, seeds, seen, limit)[:k]
            features = list(user_features(scored, seeds, seen, history_sizes[user], limit))
            relevant[user] = [row[0] for row in features[:k]]
            by_attraction = sorted(features, key=lambda row: (-row[attraction_index], row[0]))
            attractive[user] = [row[0] for row in by_attraction[:k]]
            reranked[user] = []
            rows.extend((user, *row) for row in features)

        if rows:
            frame = pd.DataFrame.from_records(rows, columns=["user", "item", *USER_FEATURES])
            frame["score"] = ranker.predict_proba(frame[USER_FEATURES])[:, 1]
            frame.sort_values(["user", "score", "item"], ascending=[True, False, True], inplace=True)
            for user, matching in groupby(frame[["user", "item"]].itertuples(index=False, name=None),
                                          key=lambda row: row[0]):
                reranked[user] = [item for _, item in islice(matching, k)]

    return {
        "Популярность": popular, "i2i · релевантность без фильтра": unfiltered,
        "i2i · релевантность после фильтра": relevant, "i2i · аттрактивность": attractive,
        "i2i · аттрактивность и CatBoost": reranked,
    }
