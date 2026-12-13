import csv
from dataclasses import dataclass
import gzip
from hashlib import blake2b
import heapq
import json
from pathlib import Path
import re
import sys

import pandas as pd


@dataclass(frozen=True)
class UserRatings:
    user: str
    train: dict[str, int]
    test: dict[str, int]


@dataclass(frozen=True)
class Split:
    user: str
    history: dict[str, int]
    attraction: dict[str, int]
    validation: dict[str, int]


def stable_key(seed, *parts):
    payload = "\0".join(map(str, (seed, *parts))).encode("utf-8")
    return int.from_bytes(blake2b(payload, digest_size=8).digest(), "big")


def parse_ratings(raw):
    ratings = json.loads(raw.replace("'", '"'))
    if not isinstance(ratings, dict):
        raise ValueError("Ожидался словарь оценок в CSV Дзена.")
    return ratings


def load_ratings(path: Path, max_users, min_train, seed):
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Подготовьте данные по инструкции в DATA.md.")

    selected = []
    users = eligible = train_size = test_size = 0
    raw_items = set()
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        for line in csv.DictReader(file):
            user = line["userId"]
            train = parse_ratings(line["trainRatings"])
            test = parse_ratings(line["testRatings"])
            users += 1
            train_size += len(train)
            test_size += len(test)
            raw_items.update(train)
            raw_items.update(test)

            binary_train = {item: rating for item, rating in train.items() if rating in (0, 1)}
            if len(binary_train) < min_train or 1 not in binary_train.values():
                continue
            eligible += 1
            priority = -stable_key(seed, "sample", user)
            if len(selected) < max_users:
                heapq.heappush(selected, (priority, user, UserRatings(user, binary_train, test)))
            elif (priority, user) > selected[0][:2]:
                heapq.heapreplace(selected, (priority, user, UserRatings(user, binary_train, test)))

    sample = [entry[2] for entry in sorted(selected, reverse=True)]
    if not sample:
        raise ValueError("После отбора пользователей не осталось взаимодействий.")
    sample_items = {item for row in sample for ratings in (row.train, row.test) for item in ratings}
    counts = pd.DataFrame([
        {"выборка": "Весь файл", "пользователи": users, "объекты": len(raw_items),
         "train": train_size, "test": test_size},
        {"выборка": "После отбора", "пользователи": len(sample), "объекты": len(sample_items),
         "train": sum(len(row.train) for row in sample), "test": sum(len(row.test) for row in sample)},
    ]).set_index("выборка")
    counts["взаимодействия"] = counts["train"] + counts["test"]
    return sample, counts, eligible


def split_train(sample, seed):
    """Make deterministic 60/20/20 partitions of each user's training interactions."""
    for row in sample:
        ordered = sorted(row.train, key=lambda item: (stable_key(seed, "split", row.user, item), item))
        first, second = 3 * len(ordered) // 5, 4 * len(ordered) // 5
        yield Split(row.user, *(
            {item: row.train[item] for item in part}
            for part in (ordered[:first], ordered[first:second], ordered[second:])
        ))


def load_metadata(path: Path, catalog, content_limit=1600):
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Подготовьте данные по инструкции в DATA.md.")
    wanted = set(catalog)
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            item = row["itemId"]
            if item in wanted:
                title = " ".join(row["title"].split())
                content = re.sub(r"https?://\S+", " ", row["content"][:content_limit])
                rows[item] = (title, f"{title} {content}".strip())
    return pd.DataFrame(
        [rows.get(item, ("", "")) for item in catalog],
        columns=["title", "text"], index=pd.Index(catalog, name="item_id"),
    )
