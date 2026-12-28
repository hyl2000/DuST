"""Stage 1. Fine-tune Qwen2-0.5B or export rankings with a saved checkpoint."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.backends.cudnn as cudnn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AdamW, AutoModelForCausalLM, AutoTokenizer

from data_io import load_examples
from metrics import getNDCG, score_auc as calAUC


def save(data, file_path):
    with open(file_path, "w", encoding='utf-8') as f:
        json.dump(data, f)


def serialize(optimizer, model, output_path):
    torch.save(
        {'state_dict': model.state_dict(), 'optimizer_state': optimizer.state_dict()},
        output_path / 'best_model.pkl',
    )


class Data(Dataset):
    def __init__(self, data, tokenizer, history_len=512, train=False):
        super().__init__()
        self.data = data
        self.tokenizer = tokenizer
        self.history_len = history_len
        self.train = train

    def __getitem__(self, index):
        history_list = self.data[index]['history']
        history = ''
        history_tag_list = self.data[index]['history_tag']
        history_tag = ''
        for i in history_list:
            history += i + ' <sep> '
        history = history[:-7]
        for tags in history_tag_list:
            temp = ''
            for i in tags:
                temp += i + '|'
            history_tag += temp[:-1] + ' <sep> '
        history_tag = history_tag[:-7]
        target = []
        label = []
        for i in self.data[index]['ground_truth']:
            target.append(i)
            label.append(1)
        for i in self.data[index]['neg_tag']:
            target.append(i)
            label.append(0)

        input_sentence = (
            self.tokenizer.encode(
                "给定用户的历史发帖与历史主题，判断用户是否会发表与目标主题相关的帖子，用“是”或“否”回复。\n历史发帖：",
                truncation=True,
                max_length=self.history_len,
            )
            + self.tokenizer.encode(history, truncation=True, max_length=self.history_len)
            + self.tokenizer.encode("\n历史主题：", truncation=True, max_length=self.history_len)
            + self.tokenizer.encode(history_tag, truncation=True, max_length=self.history_len)
            + self.tokenizer.encode("\n目标主题：", truncation=True, max_length=self.history_len)
        )
        input_ = []
        ground_truth = []
        count = 0
        for i in target:
            if self.train:
                if label[count] == 0:
                    mark = "否"
                else:
                    mark = "是"
                count += 1
                temp = input_sentence + self.tokenizer.encode(
                    i + "\n回复： " + mark, truncation=True, max_length=self.history_len
                )
                input_.append(torch.tensor(temp[:-1]))
                ground_truth.append(torch.tensor(temp[1:]))
            else:
                temp = input_sentence + self.tokenizer.encode(
                    i + "\n回复： ", truncation=True, max_length=self.history_len
                )
                input_.append(torch.tensor(temp))
                ground_truth.append(torch.tensor(temp))

        input_ = pad_sequence(input_, batch_first=True, padding_value=151649)
        ground_truth = pad_sequence(ground_truth, batch_first=True, padding_value=151649)
        return ground_truth, input_, label, self.data[index]

    def __len__(self):
        return len(self.data)

    @staticmethod
    def collate_fn(data):
        ground_truth, input_, label, ori_data = zip(*data)
        input_ = pad_sequence(input_, batch_first=True, padding_value=151649)
        ground_truth = pad_sequence(ground_truth, batch_first=True, padding_value=151649)
        return {
            'input_': input_,
            'input_mask': input_.ne(151649),
            'ground_truth': ground_truth,
            'label': label,
            'ori_data': ori_data,
        }


class PointwiseRanker:
    def __init__(self, model_name):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, truncation_side='left')
        self.tokenizer.add_tokens(['<sep>', '<tag>', '<ans>', '<pad>'])

    def valid(self, valid_loader):
        with torch.no_grad():
            auc = 0
            count = 0
            for k, batch in enumerate(valid_loader, 0):
                inputs = batch["input_"].cuda().squeeze(0)
                attention = batch["input_mask"].cuda().squeeze(0)
                outputs = []
                for i in range(0, 2):
                    inputs_ = inputs[i * 5 : (i + 1) * 5, :]
                    attention_ = attention[i * 5 : (i + 1) * 5, :]
                    output = self.model(inputs_, attention_mask=attention_)
                    outputs.append(output.logits)  # batch * len * vocab size
                scores = torch.cat(outputs, dim=0)
                del outputs, output
                logits = []
                for i in range(0, scores.size()[0]):
                    attention_list = attention[i, :].tolist()  # 取句子最后一个预测的单词
                    if 0 in attention_list:
                        idx = attention_list.index(0) - 1
                    else:
                        idx = len(attention_list) - 1
                    t_logits = scores[i, idx, [20412, 32376]].softmax(dim=-1)  # 是[20412] 否[32376]
                    logits.append(t_logits[0].item())
                del scores
                count += 1
                auc += calAUC(logits, batch["label"][0])

            auc /= count
        return auc

    def train(self, sentence, valid_sentence, max_epoch, output_path, learning_rate, clip, out_file, workers):
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        cudnn.enabled = True
        cudnn.benchmark = True
        cudnn.deterministic = True
        print(torch.__version__)
        print(torch.version.cuda)
        print(cudnn.version())

        batch_size = 1

        print('go...')

        train_dataset = Data(sentence, self.tokenizer, history_len=512, train=True)
        print("lr: ", learning_rate, "clip: ", clip)
        print("lr: ", learning_rate, "clip: ", clip, file=out_file)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            collate_fn=train_dataset.collate_fn,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
        )

        valid_batch_size = 1
        valid_dataset = Data(valid_sentence, self.tokenizer, history_len=512)
        valid_loader = torch.utils.data.DataLoader(
            dataset=valid_dataset,
            batch_size=valid_batch_size,
            shuffle=False,
            collate_fn=valid_dataset.collate_fn,
            num_workers=0,
        )

        print('build data done')
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model = self.model.cuda()
        model_optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        print('build model done')

        print('start training main model...')
        best = -1
        count_best = 0
        for i in range(max_epoch):
            print('#', i)
            print('#', i, file=out_file)
            start_time = time.time()
            total_loss = 0
            count_loss = 0
            for j, data in enumerate(train_loader, 0):
                if torch.cuda.is_available():
                    data_cuda = dict()
                    for key, value in data.items():
                        if isinstance(value, torch.Tensor):
                            data_cuda[key] = value.cuda()
                        else:
                            data_cuda[key] = value
                    data = data_cuda

                inputs_all = data["input_"].cuda().squeeze(0)
                attention_all = data["input_mask"].cuda().squeeze(0)
                ground_truth_all = data["ground_truth"].cuda().squeeze(0)

                for k in range(0, 2):
                    inputs = inputs_all[k * 5 : (k + 1) * 5, :]
                    attention = attention_all[k * 5 : (k + 1) * 5, :]
                    ground_truth = ground_truth_all[k * 5 : (k + 1) * 5, :]
                    # Preserve the original input/target slicing and LM loss.
                    outputs = self.model(inputs, attention_mask=attention, labels=ground_truth)
                    loss = outputs.loss

                    model_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    model_optimizer.step()
                    torch.cuda.empty_cache()
                    total_loss += loss.item()
                    del outputs, loss
                    count_loss += 1

            total_loss /= count_loss
            elapsed_time = time.time() - start_time
            print('Method', 'mle_train', 'Epoch', i, 'Loss ', total_loss, 'Time ', elapsed_time)
            print(
                'Method', 'mle_train', 'Epoch', i, 'Loss ', total_loss, 'Time ', elapsed_time, file=out_file
            )
            sys.stdout.flush()

            auc = self.valid(valid_loader)
            print("AUC: ", auc)
            print("AUC: ", auc, file=out_file)
            count_best += 1
            if auc > best:
                best = auc
                count_best = 0
                serialize(model_optimizer, self.model, output_path=output_path)
            if count_best > 10:
                break
            sys.stdout.flush()

    def load_checkpoint(self, path):
        self.model.resize_token_embeddings(len(self.tokenizer))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model = self.model.cuda()
        self.model.eval()

    def test(self, sentence, out_file, new_data_path):
        cudnn.enabled = True
        cudnn.benchmark = True
        cudnn.deterministic = True
        print(torch.__version__)
        print(torch.version.cuda)
        print(cudnn.version())

        new_data = []
        with torch.no_grad():
            batch_size = 1

            test_dataset = Data(sentence, self.tokenizer, history_len=512)
            test_loader = torch.utils.data.DataLoader(
                dataset=test_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=test_dataset.collate_fn,
                num_workers=0,
            )

            count = 0
            auc = 0
            ndcg = 0
            for k, batch in enumerate(test_loader, 0):
                inputs = batch["input_"].cuda().squeeze(0)
                attention = batch["input_mask"].cuda().squeeze(0)
                outputs = []
                for i in range(0, 2):
                    inputs_ = inputs[i * 5 : (i + 1) * 5, :]
                    attention_ = attention[i * 5 : (i + 1) * 5, :]
                    output = self.model(inputs_, attention_mask=attention_)
                    outputs.append(output.logits)  # batch * len * vocab size
                scores = torch.cat(outputs, dim=0)
                del outputs, output
                logits = []
                for i in range(0, scores.size()[0]):
                    attention_list = attention[i, :].tolist()
                    if 0 in attention_list:
                        idx = attention_list.index(0) - 1
                    else:
                        idx = len(attention_list) - 1
                    t_logits = scores[i, idx, [20412, 32376]].float().softmax(dim=-1)  # 是[20412] 否[32376]
                    logits.append(t_logits[0].item())
                del scores
                count += 1
                auc += calAUC(logits, batch["label"][0])
                ndcg += getNDCG(logits, batch["label"][0])

                number = 0
                logits_list = []
                for i in logits:
                    number += 1
                    logits_list.append((i, number))
                logits_list.sort(reverse=True)
                rank = []
                for i in logits_list:
                    rank.append(i[1])
                batch["ori_data"][0]["rank"] = rank
                # The archived *_ranked.json files store probabilities in rank order.
                batch["ori_data"][0]["logits"] = [pair[0] for pair in logits_list]
                new_data.append(batch["ori_data"][0])

            auc /= count
            ndcg /= count

            print("AUC:", auc)
            print("NDCG:", ndcg)
            print("AUC:", auc, file=out_file)
            print("NDCG:", ndcg, file=out_file)

            save(new_data, new_data_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage1"))
    parser.add_argument("--model", default="Qwen/Qwen2-0.5B")
    parser.add_argument("--checkpoint", type=Path, help="Skip training and load best_model.pkl")
    parser.add_argument(
        "--ranked-input", action="store_true", help="Read *_ranked.json, discarding prior scores and ranks"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "valid", "test"],
        default=["train", "valid", "test"],
        help="Splits to score",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Optional torch seed for retraining")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation is required.")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    suffix = "_ranked.json" if args.ranked_input else ".json"
    out = args.output_dir
    if args.ranked_input and out.resolve() == args.data_dir.resolve():
        parser.error("Choose a separate output directory to preserve your rankings.")
    out.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint = args.checkpoint
    if checkpoint is None:
        train = load_examples(args.data_dir / ("train" + suffix), "point")
        valid = load_examples(args.data_dir / ("valid" + suffix), "point")
        model = PointwiseRanker(args.model)
        with (out / "train.log").open("w", encoding="utf-8") as log:
            model.train(train, valid, args.epochs, out, args.lr, args.clip, log, args.workers)
        del model, train, valid
        torch.cuda.empty_cache()
        checkpoint = out / "best_model.pkl"

    if not checkpoint.is_file():
        parser.error(f"Missing point-wise checkpoint: {checkpoint}")
    model = PointwiseRanker(args.model)
    model.load_checkpoint(checkpoint)
    for split in args.splits:
        rows = load_examples(args.data_dir / (split + suffix), "point")
        print(f"Scoring {split} ({len(rows)} posts)")
        with (out / f"{split}.log").open("w", encoding="utf-8") as log:
            model.test(rows, log, out / f"{split}_ranked.json")
        del rows


if __name__ == "__main__":
    main()
