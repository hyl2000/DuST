"""Build paired sequence inputs for new runs when the original pairs are unavailable."""

import argparse
import json
from pathlib import Path

from data_io import records, check_rank, labels
from metrics import calNDCG


def pairs(item):
    num = item["rank"]
    check_rank(num)
    label = labels(item)
    fields = ("history_tag", "ground_truth", "neg_tag", "rank")
    row = {key: item[key] for key in fields}
    ndcg1 = calNDCG(num, label)
    for i in range(1, len(num)):
        new_num = num.copy()
        new_num[0] = num[i]
        new_num[i] = num[0]
        ndcg2 = calNDCG(new_num, label)
        if ndcg1 > ndcg2:
            label_ = 0
        elif ndcg1 < ndcg2:
            label_ = 1
        else:
            label_ = 2
        seq_label = [0, 0, 0]
        seq_label[label_] = 1
        yield dict(row, seq_sample=[num, new_num], seq_label=seq_label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranked-dir", type=Path, default=Path("runs/stage1"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pairs"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in ("train", "valid", "test"):
        path = args.ranked_dir / f"{split}_ranked.json"
        target = out / ("new_train.json" if split == "train" else f"{split}.json")
        if not path.is_file():
            parser.error(f"Missing Stage 1 output: {path}")
        if target.exists():
            parser.error(f"Choose a new output directory to preserve {target}")
        paths.append((path, target))
    for path, target in paths:
        count = 0
        with target.open("x", encoding="utf-8") as stream:
            stream.write("[")
            for item in records(path):
                for pair in pairs(item):
                    if count:
                        stream.write(",")
                    json.dump(pair, stream, ensure_ascii=False)
                    count += 1
            stream.write("]")
        print(f"Wrote {count} pairs to {target}")


if __name__ == "__main__":
    main()
