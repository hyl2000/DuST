# DuST

Code for [DuST: Dual-Stage Tuning of LLMs for Next-Post-Topic Prediction in Social Media Bots](https://doi.org/10.1007/s11390-026-6174-0), *Journal of Computer Science and Technology*, 2026.

DuST scores ten candidate topics for each post with Qwen2-0.5B, then refines the ranking with a Qwen2.5-3B sequence comparator. This release covers the two DuST stages in Table 4. The benchmark, model weights, experiment logs, baseline implementations and input ablations are outside this package.

## Environment

Use a Linux machine with a CUDA GPU and Python 3.10. Run commands from the repository root. The reference training environment used PyTorch 2.2.2 with CUDA 12.1 and PEFT 0.9.0. The other dependency pins provide a compatible setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Select one GPU with `CUDA_VISIBLE_DEVICES`. The scripts default to the base models `Qwen/Qwen2-0.5B` and `Qwen/Qwen2.5-3B`. Use `--model /path/to/model` on each command to load a local copy with its tokenizer. Use the same Qwen2.5-3B base for adapter training and inference.

## Evaluate an existing DuST run

Supply the original test rankings and a matching Stage 2 LoRA adapter. The adapter directory must contain `adapter_config.json` and its weights.

```bash
python rerank.py --ranked data/ranked/test_ranked.json --adapter weights/quick
```

The main experiment uses `--sort quick --threshold 0.8210`. The script prints the mean test AUC and NDCG, followed by the number of accepted comparisons. The optional bubble-sort experiment uses its own adapter and `--sort bubble --threshold 0.8805`.

These are reference values from the experiment logs. Matching a particular run requires its data split, candidate order, model state and preprocessing. New training runs can vary.

## Train and evaluate

### 1. Score the candidates

Place the three post-level files in `data/splits/`. The reference counts are 2,209 training posts, 738 validation posts and 744 test posts.

```bash
python stage1.py --data-dir data/splits --output-dir runs/stage1
```

The archived Stage 1 trainer updates the full Qwen2-0.5B model. It uses AdamW with learning rate `1e-5`, gradient clipping at `0.1`, and two groups of five candidates per post. It saves the checkpoint with the best validation AUC as `best_model.pkl` and exports `train_ranked.json`, `valid_ranked.json` and `test_ranked.json`. The test metrics appear on the console and in `runs/stage1/test.log`. Set `--seed` to control the training seed.

To score only the test set with an existing Stage 1 checkpoint, run

```bash
python stage1.py --data-dir data/splits --checkpoint weights/best_model.pkl --splits test
```

If the post-level inputs already have filenames ending in `_ranked.json`, add `--ranked-input`. This reads the post histories and candidate lists and computes fresh scores. Use a separate output directory.

### 2. Train the comparator

For the reference experiment, supply the original sequence pairs in `data/pairs/`. The trainer reads `new_train.json` (3,000 pairs) and `valid.json` (1,500 pairs). Add `--test-pairs` to evaluate the comparator on `test.json` (1,500 pairs).

```bash
python train_stage2.py --data-dir data/pairs --output-dir runs/stage2
```

For new runs without saved pairs, generate them from Stage 1 outputs first. This utility enumerates swap proposals and labels them by NDCG. The original sampling script was unavailable, so the generated pool cannot recover the exact historical sample. Choose an unused output directory.

```bash
python prepare_pairs.py --ranked-dir runs/stage1 --output-dir runs/pairs
python train_stage2.py --data-dir runs/pairs --output-dir runs/stage2
```

The trainer loads the base in 8-bit mode and trains LoRA adapters on `q_proj` and `v_proj` with rank 8, alpha 16 and dropout 0.05. Defaults are AdamW, batch size 4, learning rate `5e-4` and gradient clipping at `0.1`. The highest validation pair AUC selects `runs/stage2/adapter/`. Both trainers accept `--epochs`, `--lr`, `--clip` and `--workers`.

### 3. Evaluate the final ranking

```bash
python rerank.py --ranked runs/stage1/test_ranked.json --adapter runs/stage2/adapter
```

Use this command for the final DuST metrics. The training logs report pair classification diagnostics. Set `--threshold` explicitly when evaluating a different operating point selected on validation data.

## Input format

All inputs are UTF-8 JSON arrays. Keep the original order of each candidate list. Do not deduplicate topics.

| Input | Fields |
| --- | --- |
| `train.json`, `valid.json`, `test.json` in the splits directory | `history` is a list of post strings. `history_tag` is a list of lists of topic strings. `ground_truth` and `neg_tag` are lists of positive and negative topics with ten entries in total and at least one of each. |
| `*_ranked.json` | Each post has a `rank` permutation of IDs 1 through 10 indexing `ground_truth + neg_tag`. The exporter also writes the ordered probabilities in `logits`. Reranking needs `history_tag`, `ground_truth`, `neg_tag` and `rank`. |
| `new_train.json`, `valid.json`, `test.json` in the pairs directory | Each record has the reranking fields plus `seq_sample` (two permutations) and `seq_label` (one-hot preference in the order first, second, tie). |

## Optional spreadsheet preprocessing

Use the prepared splits when reproducing the benchmark. The legacy spreadsheet conversion is available for the original export layout.

```bash
python -m pip install --use-pep517 openpyxl==3.1.5 zhconv==1.4.3
python preprocess.py --raw-xlsx data/posts.xlsx --output-dir data/splits
```

The raw worksheet has a header and uses zero-based columns 5, 17, 24, 26 and 36 for time, hashtags, text, user and engagement. Alternatively, `--xlsx` reads the prepared headerless sheet sorted by user and time with those five fields in order and pipe-separated topics. The legacy splitter emits a group at each user boundary. Use `--include-final-user` to include the trailing group in a new split.

Generated rankings retain private histories. Keep the data, checkpoints and run directories out of public releases.
