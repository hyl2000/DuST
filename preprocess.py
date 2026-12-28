"""Optional conversion of the original spreadsheets to Stage 1 split files."""

import argparse
import json
from pathlib import Path

from openpyxl import load_workbook


def save(data, file_path):
    with open(file_path, "w", encoding='utf-8') as f:
        json.dump(data, f)


def read_raw_xlsx(file_path):
    import zhconv

    wb = load_workbook(file_path)
    sheet = wb.active
    data = []
    count = 0
    for row in sheet.iter_rows(values_only=True):
        if count != 0:
            if row[17] and '#' in row[17]:
                tag = row[17][1:-1].replace("\"", '').replace(",", '').split('#')[1:]
            else:
                continue
            for i in range(len(tag)):
                tag[i] = zhconv.convert(tag[i], 'zh-hans')
            tag_str = ''
            for i in tag:
                tag_str += i + '|'
            data.append(
                (
                    row[5],
                    tag_str[:-1],
                    zhconv.convert(row[24] or '', 'zh-hans').replace('\n', ' '),
                    row[26],
                    row[36],
                )
            )  # 日期、hash tag、内容、昵称、交互数量
        count = 1
    return data


def read_xlsx(file_path):
    wb = load_workbook(file_path)
    sheet = wb.active
    data = []
    user_post = []
    for row in sheet.iter_rows(values_only=True):
        if row[1] != ' ':
            data.append(row)  # 日期、hash tag、内容、昵称、交互数量
            user_post.append((row[0], row[1], row[3]))
    return data, user_post


def split(data, user_post, output_dir, include_final_user=False):
    user_post.sort(key=lambda x: x[0])
    train = []
    valid = []
    test = []
    temp = []
    history = []
    history_tag = []
    last = '-'
    for item in data:
        if item[3] != last:
            if last != '-':
                length = len(temp)
                train.extend(temp[: int(length * 0.6)])
                valid.extend(temp[int(length * 0.6) : int(length * 0.8)])
                test.extend(temp[int(length * 0.8) :])
            temp = []
            history = []
            history_tag = []
            last = item[3]
        if len(history) > 10:
            index = user_post.index((item[0], item[1], item[3]))
            user_name = item[3]
            neg_tag = []

            now_index = index
            while True:
                if user_post[now_index][2] != user_name:
                    neg_tag.extend(user_post[now_index][1].split("|"))
                now_index += 1
                if len(neg_tag) >= 9 or now_index == len(user_post):
                    break
            if len(neg_tag) < 9:
                now_index = index
                while now_index >= 0:
                    if user_post[now_index][2] != user_name:
                        neg_tag.extend(user_post[now_index][1].split("|"))
                    now_index -= 1
                    if len(neg_tag) >= 9:
                        break

            sample = dict()
            sample["history"] = history[:-10]
            sample["history_tag"] = history_tag[:-10]
            sample["ground_truth"] = item[1].split("|")
            if len(sample["ground_truth"]) < 10:
                sample["neg_tag"] = neg_tag[: (10 - len(sample["ground_truth"]))]
            else:
                sample["neg_tag"] = []
            if len(sample["neg_tag"]) == 0:
                continue
            if len(sample["neg_tag"]) + len(sample["ground_truth"]) != 10:
                raise ValueError("Insufficient candidates from other users")
            sample["ground_truth_post"] = item[2]
            temp.append(sample)
        history_tag.append(item[1].split("|"))
        history.append(item[2])
    # The archived split flushed a group only at a user boundary.
    if include_final_user:
        length = len(temp)
        train.extend(temp[: int(length * 0.6)])
        valid.extend(temp[int(length * 0.6) : int(length * 0.8)])
        test.extend(temp[int(length * 0.8) :])
    print("train / valid / test", len(train), len(valid), len(test))
    save(train, output_dir / "train.json")
    save(valid, output_dir / "valid.json")
    save(test, output_dir / "test.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw-xlsx", type=Path, help="Original export with a header")
    group.add_argument("--xlsx", type=Path, help="Prepared sheet without a header")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/splits"))
    parser.add_argument(
        "--include-final-user",
        action="store_true",
        help="Also emit the last user group when creating a new split",
    )
    args = parser.parse_args()
    if args.raw_xlsx:
        data = read_raw_xlsx(args.raw_xlsx)
        data.sort(key=lambda x: (x[3], x[0]))
        user_post = [(row[0], row[1], row[3]) for row in data]
    else:
        data, user_post = read_xlsx(args.xlsx)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split(data, user_post, args.output_dir, args.include_final_user)


if __name__ == "__main__":
    main()
