"""Apply the DuST verifier to full Stage 1 lists and report per-post mean AUC and NDCG."""

import argparse
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from peft import PeftModel
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_io import load_examples
from metrics import calAUC, calNDCG
from train_stage2 import set_seed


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

        rank = self.data[index]["rank"].copy()  # 排好的顺序，不是本来应该在的位置
        seq = self.data[index]["rank"]  # 排好的顺序，不是本来应该在的位置
        tag_all = self.data[index]["ground_truth"] + self.data[index]["neg_tag"]

        label = []
        for i in self.data[index]['ground_truth']:
            label.append(1)
        for i in self.data[index]['neg_tag']:
            label.append(0)

        return seq, label, history_tag, rank, tag_all

    def __len__(self):
        return len(self.data)

    @staticmethod
    def collate_fn(data):
        seq, label, history_tag, rank, tag_all = zip(*data)
        return {
            'seq': seq,
            'label': label,
            'history_tag': history_tag,
            'rank': rank,
            'tag_all': tag_all,
        }


def compare(model, inputs, threshold):
    """Return True to keep the first sequence, False to accept the alternative."""
    scores = model(inputs).logits  # batch * len * vocab size
    idx = inputs.size()[1] - 1
    logits2 = scores[0, idx, [20412, 32376]].float().softmax(dim=-1)  # 是[20412] 否[32376]

    if logits2[0].item() >= threshold:
        return False, logits2
    else:
        return True, logits2


def make_prompt(history_tag, rank, tag_all, seq1, seq2, tokenizer):
    history_len = 512

    tag_list = []
    count = 0
    for i in rank:
        tag_list.append(tag_all[i - 1])
        count += 1

    seq1_list = []
    for i in seq1:
        idx = rank.index(i)
        seq1_list.append(tag_list[idx])
    seq2_list = []
    for i in seq2:
        idx = rank.index(i)
        seq2_list.append(tag_list[idx])
    seq1 = '[' + ', '.join(seq1_list) + ']'
    seq2 = '[' + ', '.join(seq2_list) + ']'

    input_sentence2 = (
        tokenizer.encode(
            "给定用户的历史发帖主题与需要按照发帖可能性排序的话题，然后给出两个已经按照发帖可能性从大到小排好序的话题序列，如果第二个序列比第一个更接近正确答案或者二者可能性一样，回复“是”，否则回复“否”。",
            truncation=True,
            max_length=history_len,
        )
        + tokenizer.encode("\n历史主题：", truncation=True, max_length=history_len)
        + tokenizer.encode(history_tag, truncation=True, max_length=history_len)
        + tokenizer.encode("\n话题序列1：" + seq1, truncation=True, max_length=history_len)
        + tokenizer.encode("\n话题序列2：" + seq2, truncation=True, max_length=history_len)
        + tokenizer.encode("\n回复： ", truncation=True, max_length=history_len)
    )
    return torch.tensor(input_sentence2).cuda().unsqueeze(0)


def QuickSort(num, history_tag, rank, tag_all, tokenizer, model, threshold, probabilities):
    if len(num) <= 1:  # 边界条件
        return num
    key = num[0]  # 取数组的第一个数为基准数
    llist, rlist, mlist = [], [], [key]  # 定义空列表，分别存储小于/大于/等于基准数的元素
    for i in range(1, len(num)):  # 遍历数组，把元素归类到3个列表中
        new_num = num.copy()
        new_num[0] = num[i]
        new_num[i] = num[0]
        prompt = make_prompt(history_tag, rank, tag_all, num, new_num, tokenizer)
        result, logits = compare(model, prompt, threshold)  # True代表num好于new_num
        probabilities.append(logits[0].item())
        if result:
            rlist.append(num[i])
        else:
            llist.append(num[i])
    return llist + mlist + rlist


def bubbleSort(num, history_tag, rank, tag_all, tokenizer, model, threshold, probabilities):
    n = len(num)
    for i in range(n):
        for j in range(0, n - i - 1):
            new_num = num.copy()
            new_num[j] = num[j + 1]
            new_num[j + 1] = num[j]

            prompt = make_prompt(history_tag, rank, tag_all, num, new_num, tokenizer)
            result, logits = compare(model, prompt, threshold)  # True代表num好于new_num
            probabilities.append(logits[0].item())

            if not result:
                num = new_num
    return num


def rerank(sentence, model_name, adapter, sort, threshold):
    model2 = AutoModelForCausalLM.from_pretrained(model_name, load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, truncation_side='left')
    set_seed(42, True)
    tokenizer.add_tokens(['<sep>', '<tag>', '<ans>', '<pad>'])
    cudnn.enabled = True
    cudnn.benchmark = True
    cudnn.deterministic = True
    print(torch.__version__)
    print(torch.version.cuda)
    print(cudnn.version())

    with torch.no_grad():
        batch_size = 1
        total_samples = len(sentence)

        test_dataset = Data(sentence, tokenizer, history_len=512)
        lora_weights2 = str(adapter)
        print(lora_weights2)
        test_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=test_dataset.collate_fn,
            num_workers=0,
        )

        model2.resize_token_embeddings(len(tokenizer))

        model2 = PeftModel.from_pretrained(
            model2,
            lora_weights2,
            load_in_8bit_fp32_cpu_offload=True,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        set_seed(42, True)

        probabilities = []
        auc = 0
        ndcg = 0
        count = 0
        for k, batch in enumerate(test_loader, 0):
            if k % 10 == 0:
                print(k, '/', total_samples)
            seq = batch["seq"][0]
            label = batch['label'][0]
            history_tag = batch["history_tag"][0]
            rank = batch["rank"][0]
            tag_all = batch["tag_all"][0]
            result = sort(seq, history_tag, rank, tag_all, tokenizer, model2, threshold, probabilities)
            auc += calAUC(result, label)
            ndcg += calNDCG(result, label)
            count += 1
        auc /= count
        ndcg /= count
        print("AUC: ", auc, "NDCG: ", ndcg)
        accepted = sum(p >= threshold for p in probabilities)
        print(f"Accepted {accepted} / {len(probabilities)} comparisons on {count} posts")
        return auc, ndcg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranked", type=Path, required=True, help="Stage 1 test_ranked.json")
    parser.add_argument("--adapter", type=Path, required=True, help="Local PEFT adapter directory")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B")
    parser.add_argument(
        "--sort",
        choices=["quick", "bubble"],
        default="quick",
        help="One quicksort partition (main) or full bubble sort (auxiliary)",
    )
    parser.add_argument("--threshold", type=float, help="Default 0.8210 for quick, 0.8805 for bubble")
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = 0.8210 if args.sort == "quick" else 0.8805
    if not 0 <= args.threshold <= 1:
        parser.error("Expected a probability threshold in [0, 1]")
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"Missing adapter_config.json in {args.adapter}")
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation is required.")
    set_seed(42, True)
    rows = load_examples(args.ranked, "ranked")
    sort = QuickSort if args.sort == "quick" else bubbleSort
    print(f"Sort = {args.sort}, threshold = {args.threshold}")
    rerank(rows, args.model, args.adapter, sort, args.threshold)


if __name__ == "__main__":
    main()
