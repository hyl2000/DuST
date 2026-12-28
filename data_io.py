"""Read the original UTF-8 JSON arrays one record at a time."""

import json
from pathlib import Path


def records(path):
    """Keep memory bounded even for multi-GB arrays on a single line."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8-sig") as stream:
        buf = ""
        pos = 0
        state = "start"
        count = 0
        while True:
            chunk = stream.read(2**20)
            buf = buf[pos:] + chunk
            pos = 0
            while pos < len(buf):
                c = buf[pos]
                if c in " \r\n\t":
                    pos += 1
                    continue
                if state == "start" and c == "[":
                    state = "first"
                elif state == "comma" and c == ",":
                    state = "next"
                elif state in ("first", "comma") and c == "]":
                    state = "end"
                elif state in ("first", "next") and c == "{":
                    try:
                        item, pos = decoder.raw_decode(buf, pos)
                    except json.JSONDecodeError:
                        if not chunk:
                            raise
                        break
                    yield item
                    count += 1
                    state = "comma"
                    continue
                else:
                    raise ValueError(f"{path}: invalid array near record {count + 1}")
                pos += 1
            if not chunk:
                break
        if state != "end" or not count:
            raise ValueError(f"{path}: empty or incomplete JSON array")


def check_rank(rank):
    if sorted(rank) != list(range(1, 11)) or any(type(i) is not int for i in rank):
        raise ValueError("Expected a permutation of the one-based IDs 1..10")


def labels(item):
    n_pos, n_neg = len(item["ground_truth"]), len(item["neg_tag"])
    if not n_pos or not n_neg or n_pos + n_neg != 10:
        raise ValueError("Expected 10 topics with at least one positive and one negative")
    return [1] * n_pos + [0] * n_neg


def load_examples(path, kind):
    """Keep only the fields the selected stage consumes."""
    keys = ["history_tag", "ground_truth", "neg_tag"]
    if kind == "point":
        keys.append("history")
    else:
        keys.append("rank")
    if kind == "pair":
        keys.extend(["seq_sample", "seq_label"])
    rows = []
    for index, row in enumerate(records(path), 1):
        try:
            labels(row)
            if kind != "pair" and "seq_sample" in row:
                raise ValueError("Pair file supplied where one row per post was expected")
            if kind != "point":
                check_rank(row["rank"])
            if kind == "pair":
                first, second = row["seq_sample"]
                check_rank(first)
                check_rank(second)
                if sorted(row["seq_label"]) != [0, 0, 1]:
                    raise ValueError("Expected a three-way one-hot seq_label")
            rows.append({key: row[key] for key in keys})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}, row {index}: {exc}") from exc
    return rows
