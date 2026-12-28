"""Original point-wise (scores) and list-wise (rank IDs) evaluation functions."""

import math
from itertools import product

from sklearn.metrics import auc, roc_curve


def score_auc(prob, labels):
    """ROC AUC for one post with probabilities in candidate-ID order."""
    fpr, tpr, thresholds = roc_curve(labels, prob, pos_label=1)
    auc_score = auc(fpr, tpr)

    return auc_score


def getNDCG(logits, label, k=None):
    """
    计算 NDCG 指标
    :param logits: 按候选编号排列的预测分数
    :param label: 按候选编号排列的二元相关性标签
    :param k: 计算前 k 个排名（如果为 None，则计算整个排名）
    :return: NDCG 值
    """
    # 如果 k 为 None，取完整排名长度
    true_relevant_items = []

    count = 1
    for i in label:
        if i == 1:
            true_relevant_items.append(count)
        count += 1

    predicted_ranking = []
    logits_list = []
    count = 0
    for i in logits:
        count += 1
        logits_list.append((i, count))
    logits_list.sort(reverse=True)
    for pair in logits_list:
        predicted_ranking.append(pair[1])

    if k is None:
        k = len(predicted_ranking)

    # 截取前 k 个预测排名
    predicted_ranking = predicted_ranking[:k]

    # 计算 DCG
    dcg = 0.0
    for i, item in enumerate(predicted_ranking):
        if item in true_relevant_items:  # 如果物品在相关物品列表中
            rel_i = 1  # 相关性为 1
        else:
            rel_i = 0  # 非相关性为 0
        dcg += rel_i / math.log2(i + 2)  # log2(i+2) 因为 i 从 0 开始

    # 计算 IDCG
    ideal_ranking = [1] * min(len(true_relevant_items), k) + [0] * (k - len(true_relevant_items))
    idcg = sum(rel_i / math.log2(i + 2) for i, rel_i in enumerate(ideal_ranking))

    # 如果 IDCG 为 0，则返回 0 避免除以 0
    if idcg == 0:
        return 0.0

    # 计算 NDCG
    return dcg / idcg


def calAUC(predicted_ranking, label):
    """
    计算AUC指标。

    :param predicted_ranking: List[int], 推荐系统给出的物品预测排名，按预测可能性从高到低排序。
    :param label: 按候选编号排列的二元相关性标签。
    :return: float, AUC指标。
    """
    # 获取正样本和负样本
    positive_items = []
    count = 1
    for i in label:
        if i == 1:
            positive_items.append(count)
        count += 1
    all_items = set(predicted_ranking)
    positive_set = set(positive_items)
    negative_set = all_items - positive_set

    # 获取正样本和负样本的排名
    item_to_rank = {item: rank for rank, item in enumerate(predicted_ranking, start=1)}

    # 比较正负样本对
    score = 0
    total_pairs = 0
    for positive, negative in product(positive_set, negative_set):
        total_pairs += 1
        if item_to_rank[positive] < item_to_rank[negative]:
            score += 1
        elif item_to_rank[positive] == item_to_rank[negative]:
            score += 0.5

    # 计算AUC
    auc = score / total_pairs if total_pairs > 0 else 0
    return auc


def calNDCG(predicted_ranking, label, k=None):
    """
    计算 NDCG 指标
    :param predicted_ranking: 推荐系统预测的排名列表（从高到低）
    :param label: 按候选编号排列的二元相关性标签
    :param k: 计算前 k 个排名（如果为 None，则计算整个排名）
    :return: NDCG 值
    """
    # 如果 k 为 None，取完整排名长度
    true_relevant_items = []

    count = 1
    for i in label:
        if i == 1:
            true_relevant_items.append(count)
        count += 1

    if k is None:
        k = len(predicted_ranking)

    # 截取前 k 个预测排名
    predicted_ranking = predicted_ranking[:k]

    # 计算 DCG
    dcg = 0.0
    for i, item in enumerate(predicted_ranking):
        if item in true_relevant_items:  # 如果物品在相关物品列表中
            rel_i = 1  # 相关性为 1
        else:
            rel_i = 0  # 非相关性为 0
        dcg += rel_i / math.log2(i + 2)  # log2(i+2) 因为 i 从 0 开始

    # 计算 IDCG
    ideal_ranking = [1] * min(len(true_relevant_items), k) + [0] * (k - len(true_relevant_items))
    idcg = sum(rel_i / math.log2(i + 2) for i, rel_i in enumerate(ideal_ranking))

    # 如果 IDCG 为 0，则返回 0 避免除以 0
    if idcg == 0:
        return 0.0

    # 计算 NDCG
    return dcg / idcg
