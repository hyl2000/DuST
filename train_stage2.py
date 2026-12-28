"""Stage 2. Train the Qwen2.5-3B LoRA sequence comparator."""

import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import roc_auc_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AdamW, AutoModelForCausalLM, AutoTokenizer

from data_io import load_examples


def set_seed(seed, cuda=False):
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU

    os.environ['PYTHONHASHSEED'] = str(seed)


def calACC(logits, label, best_logits):
    count = 0
    right = 0
    for i in range(len(logits)):
        count += 1
        if ((logits[i][0] >= logits[i][1]) and (label[i][1] == 1 or label[i][2] == 1)) or (
            (logits[i][0] < logits[i][1]) and (label[i][0] == 1)
        ):
            right += 1
    return right, count


def calAUC(logits, label_all):
    label = []
    for item in label_all:
        label.append(item[0])
    label = np.array(label)
    logits = np.array(logits)

    auc_value = roc_auc_score(label, logits)
    return auc_value


class Data(Dataset):
    def __init__(self, data, tokenizer, history_len=512, train=False):
        super().__init__()
        self.data = data
        self.tokenizer = tokenizer
        self.history_len = history_len
        self.train = train

    def __getitem__(self, index):
        history_tag_list = self.data[index]['history_tag']
        history_tag = ''
        for tags in history_tag_list:
            temp = ''
            for i in tags:
                temp += i + '|'
            history_tag += temp[:-1] + ' <sep> '
        history_tag = history_tag[:-7]
        target = self.data[index]['seq_sample']
        label = self.data[index]['seq_label']
        if label[0] == 1:
            auc_label = [0, 1]
        else:
            auc_label = [1, 0]
        seq1 = target[0]
        seq2 = target[1]

        rank = self.data[index]["rank"]  # 排好的顺序，不是本来应该在的位置
        tag_all = self.data[index]["ground_truth"] + self.data[index]["neg_tag"]
        tag_list = []
        count = 0
        for i in rank:
            tag_list.append(tag_all[i - 1])
            count += 1
        seq1_list = []
        for i in seq1:
            idx = rank.index(i)
            seq1_list.append(tag_list[idx])
            count += 1
        seq2_list = []
        for i in seq2:
            idx = rank.index(i)
            seq2_list.append(tag_list[idx])
            count += 1
        seq1 = '[' + ', '.join(seq1_list) + ']'
        seq2 = '[' + ', '.join(seq2_list) + ']'

        input_sentence = (
            self.tokenizer.encode(
                "给定用户的历史发帖主题与需要按照发帖可能性排序的话题，然后给出两个已经按照发帖可能性从大到小排好序的话题序列，如果第二个序列比第一个更接近正确答案或者二者可能性一样，回复“是”，否则回复“否”。",
                truncation=True,
                max_length=self.history_len,
            )
            + self.tokenizer.encode("\n历史主题：", truncation=True, max_length=self.history_len)
            + self.tokenizer.encode(history_tag, truncation=True, max_length=self.history_len)
            + self.tokenizer.encode("\n话题序列1：" + seq1, truncation=True, max_length=self.history_len)
            + self.tokenizer.encode("\n话题序列2：" + seq2, truncation=True, max_length=self.history_len)
        )

        if self.train:
            if label[0] == 1:
                mark = "否"
            else:
                mark = "是"
            temp = input_sentence + self.tokenizer.encode(
                "\n回复： " + mark, truncation=True, max_length=self.history_len
            )
            input_ = torch.tensor(temp[:-1])
            ground_truth = torch.tensor(temp[1:])
        else:
            temp = input_sentence + self.tokenizer.encode(
                "\n回复： ", truncation=True, max_length=self.history_len
            )
            input_ = torch.tensor(temp)
            ground_truth = torch.tensor(temp)

        return ground_truth, input_, label, auc_label

    def __len__(self):
        return len(self.data)

    @staticmethod
    def collate_fn(data):
        ground_truth, input_, label, auc_label = zip(*data)
        input_ = pad_sequence(input_, batch_first=True, padding_value=151649)
        ground_truth = pad_sequence(ground_truth, batch_first=True, padding_value=151649)
        return {
            'input_': input_,
            'input_mask': input_.ne(151649),
            'ground_truth': ground_truth,
            'label': label,
            'auc_label': auc_label,
        }


class ListwiseRanker:
    def __init__(self, model_name):
        self.model = AutoModelForCausalLM.from_pretrained(model_name, load_in_8bit=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, truncation_side='left')
        set_seed(2025, True)
        self.tokenizer.add_tokens(['<sep>', '<tag>', '<ans>', '<pad>'])

    def valid(self, valid_loader, best_logits):
        with torch.no_grad():
            acc = 0
            auc = 0
            count = 0
            all_logits = []
            all_label = []
            for k, batch in enumerate(valid_loader, 0):
                inputs = batch["input_"].cuda()
                attention = batch["input_mask"].cuda()
                scores = self.model(inputs, attention_mask=attention).logits  # batch * len * vocab size
                logits = []
                acc_logits = []
                for i in range(0, scores.size()[0]):
                    attention_list = attention[i, :].tolist()  # 取句子最后一个预测的单词
                    if 0 in attention_list:
                        idx = attention_list.index(0) - 1
                    else:
                        idx = len(attention_list) - 1
                    t_logits = scores[i, idx, [20412, 32376]].softmax(dim=-1)  # 是[20412] 否[32376]
                    if t_logits[0].item() >= t_logits[1].item():
                        logits.append(1)
                    else:
                        logits.append(0)
                    acc_logits.append((t_logits[0].item(), t_logits[1].item()))
                acc_, count_ = calACC(acc_logits, batch["label"], best_logits)
                del scores
                all_logits.extend(logits)
                all_label.extend(batch["auc_label"])
                acc += acc_
                count += count_

            auc = calAUC(all_logits, all_label)
            acc /= count
        return acc, auc

    def train(self, sentence, valid_sentence, max_epoch, output_path, learning_rate, clip, out_file, workers):
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        cudnn.enabled = True
        cudnn.benchmark = True
        cudnn.deterministic = True
        print(torch.__version__)
        print(torch.version.cuda)
        print(cudnn.version())

        batch_size = 4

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

        valid_batch_size = 4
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

        self.model = prepare_model_for_kbit_training(self.model)
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, config)
        model_optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        self.model.print_trainable_parameters()
        set_seed(42, True)

        print('build model done')

        print('start training main model...')
        best = -1
        count_best = 0
        ranked_logits = []
        best_logits = 0.5
        for e in range(max_epoch):
            print('#', e)
            print('#', e, file=out_file)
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

                inputs = data["input_"].cuda()
                attention = data["input_mask"].cuda()
                ground_truth = data["ground_truth"].cuda()

                output = self.model(inputs, attention_mask=attention, labels=ground_truth)
                loss = output.loss
                scores = output.logits  # batch * len * vocab size
                for i in range(0, scores.size()[0]):
                    attention_list = attention[i, :].tolist()
                    if 0 in attention_list:
                        idx = attention_list.index(0) - 1
                    else:
                        idx = len(attention_list) - 1
                    t_logits = scores[i, idx, [20412, 32376]].softmax(dim=-1)
                    ranked_logits.append(t_logits[0].item())

                model_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                model_optimizer.step()
                torch.cuda.empty_cache()
                total_loss += loss.item()
                del output, scores, t_logits, loss
                count_loss += 1

            total_loss /= count_loss
            elapsed_time = time.time() - start_time
            print('Method', 'mle_train', 'Epoch', e, 'Loss ', total_loss, 'Time ', elapsed_time)
            print(
                'Method', 'mle_train', 'Epoch', e, 'Loss ', total_loss, 'Time ', elapsed_time, file=out_file
            )
            sys.stdout.flush()
            ranked_logits.sort(reverse=True)
            len_ = int(len(ranked_logits) * 0.36)
            target_logits = ranked_logits[len_]

            acc, auc = self.valid(valid_loader, target_logits)
            print("Validation pair ACC: ", acc)
            print("Validation pair ACC: ", acc, file=out_file)
            print("Validation pair AUC: ", auc)
            print("Validation pair AUC: ", auc, file=out_file)
            print("target_logits: ", target_logits)
            print("target_logits: ", target_logits, file=out_file)
            count_best += 1
            if auc > best:
                best = auc
                count_best = 0
                output_dir = output_path / 'adapter'
                # Only the q_proj and v_proj LoRA matrices are trained.
                self.model.save_pretrained(output_dir, save_embedding_layers=False)
                best_logits = target_logits
                print(f"Saved adapter from epoch {e} at {output_dir}")
            if count_best > 20:
                break
            sys.stdout.flush()
        return best_logits

    def test(self, sentence, output_path, lr, clip, out_file, best_logits):
        cudnn.enabled = True
        cudnn.benchmark = True
        cudnn.deterministic = True
        print(torch.__version__)
        print(torch.version.cuda)
        print(cudnn.version())

        with torch.no_grad():
            batch_size = 4

            test_dataset = Data(sentence, self.tokenizer, history_len=512)
            lora_weights = str(output_path / 'adapter')
            test_loader = torch.utils.data.DataLoader(
                dataset=test_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=test_dataset.collate_fn,
                num_workers=0,
            )

            self.model.resize_token_embeddings(len(self.tokenizer))
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_weights,
                load_in_8bit_fp32_cpu_offload=True,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            set_seed(42, True)
            count = 0
            acc = 0
            auc = 0
            all_logits = []
            all_label = []
            for k, batch in enumerate(test_loader, 0):
                inputs = batch["input_"].cuda()
                attention = batch["input_mask"].cuda()
                scores = self.model(inputs, attention_mask=attention).logits  # batch * len * vocab size
                logits = []
                acc_logits = []
                for i in range(0, scores.size()[0]):
                    attention_list = attention[i, :].tolist()
                    if 0 in attention_list:
                        idx = attention_list.index(0) - 1
                    else:
                        idx = len(attention_list) - 1
                    t_logits = scores[i, idx, [20412, 32376]].softmax(dim=-1)  # 是[20412] 否[32376]
                    acc_logits.append((t_logits[0].item(), t_logits[1].item()))
                    if t_logits[0].item() >= t_logits[1].item():
                        logits.append(1)
                    else:
                        logits.append(0)
                acc_, count_ = calACC(acc_logits, batch["label"], best_logits)
                del scores
                all_logits.extend(logits)
                all_label.extend(batch["auc_label"])
                acc += acc_
                count += count_

            acc /= count
            auc = calAUC(all_logits, all_label)

            print("lr: ", lr, "clip: ", clip)
            print("Test pair ACC:", acc)
            print("Test pair AUC:", auc)
            print("lr: ", lr, "clip: ", clip, file=out_file)
            print("Test pair ACC:", acc, file=out_file)
            print("Test pair AUC:", auc, file=out_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of paired lists")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--test-pairs", action="store_true", help="Also report comparator diagnostics on test.json"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation is required.")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train_data = load_examples(args.data_dir / "new_train.json", "pair")
    valid_data = load_examples(args.data_dir / "valid.json", "pair")
    print(f"Training on {len(train_data)} pairs, validating on {len(valid_data)}")
    set_seed(42, True)
    model = ListwiseRanker(args.model)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        best_logits = model.train(
            train_data, valid_data, args.epochs, out, args.lr, args.clip, log, args.workers
        )
    if args.test_pairs:
        del model, train_data, valid_data
        torch.cuda.empty_cache()
        test_data = load_examples(args.data_dir / "test.json", "pair")
        test_model = ListwiseRanker(args.model)
        with (out / "test_pairs.log").open("w", encoding="utf-8") as log:
            test_model.test(test_data, out, args.lr, args.clip, log, best_logits)


if __name__ == "__main__":
    main()
