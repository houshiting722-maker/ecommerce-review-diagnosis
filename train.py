"""离线训练与评估主程序：完成数据清洗、近重复分组、分层分组划分、折内 TF-IDF 交叉验证与三模型评估。"""

from collections import Counter, defaultdict
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sentiment import OUT, ROOT, clean, tokenize


def groups_for(keys):
    """基于字符 3-gram Jaccard >= 0.8 对近重复评论进行并查集聚类，防止高度相似文本跨数据集泄漏。"""
    # 为每条评论的去空白规范化键构建字符 3-gram 集合（长度 < 3 时集合为空，仅依赖前序精确去重）
    grams = [set(s[i:i+3] for i in range(len(s)-2)) for s in keys]
    frequency = Counter(g for row in grams for g in row)
    index = defaultdict(list)
    parent = list(range(len(keys)))

    def root(i):
        # 带路径压缩的并查集查根
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(grams):
        if not row:
            continue
        # 按全集词频升序排列，取前 len(row)//5 + 1 个稀有前缀构建倒排索引，保证 Jaccard >= 0.8 无漏检
        ordered = sorted(row, key=lambda g: (frequency[g], g))
        prefix = ordered[:len(row)//5 + 1]
        candidates = {j for g in prefix for j in index[g]}
        for j in candidates:
            other = grams[j]
            # 长度比剪枝：Jaccard >= 0.8 必要条件为 min(|A|,|B|) / max(|A|,|B|) >= 0.8
            if 5 * min(len(row), len(other)) < 4 * max(len(row), len(other)):
                continue
            # 精确检验 |A ∩ B| / |A ∪ B| >= 4/5，满足则合并至同一相似文本组
            if 5 * len(row & other) >= 4 * len(row | other):
                parent[root(i)] = root(j)
        for g in prefix:
            index[g].append(i)
    return np.array([root(i) for i in range(len(keys))])


def prepare():
    """读取原始语料并依次完成品类筛选、无效正文清除、标签冲突剔除、精确去重、分词与相似分组。"""
    data = pd.read_csv(ROOT / "online_shopping_10_cats.csv")
    counts = {"原始记录": len(data)}
    # 剔除非实物商品“酒店”类，仅保留合法二分类标签（0=负面，1=正面）
    data = data.loc[data.cat.ne("酒店") & data.label.isin([0, 1])].copy()
    counts["商品评论"] = len(data)
    # 构造去空白规范化比较键，过滤空文本与纯标点记录
    data["key"] = data.review.fillna("").map(clean).str.replace(" ", "", regex=False)
    data = data[data.key.ne("")]
    counts["有效文本"] = len(data)
    # 若同一比较键同时存在正负两种标签，则将冲突键对应记录全部剔除
    data = data[data.groupby("key").label.transform("nunique").eq(1)]
    counts["排除标签冲突后"] = len(data)
    # 对同标签精确重复文本仅保留首条记录
    data = data.drop_duplicates("key").copy()
    counts["去重后"] = len(data)
    # 从原始评论重新调用统一分词函数（保留词间空格边界），剔除全由停用词构成的分词后空文本
    data["tokens"] = data.review.map(tokenize)
    data = data[data.tokens.ne("")].reset_index(drop=True)
    data["length"] = data.key.str.len()
    data["group"] = groups_for(data.key)
    counts["可建模评论"] = len(data)
    counts["相似文本组数"] = data.group.nunique()
    print(counts, flush=True)
    return data, counts


def split(data, n, seed):
    """分层分组划分：在保持正负标签比例的同时，强制断言同一相似文本组不跨集合出现。"""
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for a, b in splitter.split(data, data.label, data.group):
        assert set(data.group.iloc[a]).isdisjoint(data.group.iloc[b])
        yield data.iloc[a], data.iloc[b]


def vectorizer(kind, n):
    """构建 TF-IDF 向量化器。

    kind="word" 为词级 n-gram（输入已分词的 tokens），kind="char" 为字符 n-gram（输入清洗后未分词的
    key，对未登录词、错别字与口语化表达更鲁棒）。两者均 min_df=2、sublinear_tf、L2 归一化。
    """
    if kind == "char":
        return TfidfVectorizer(analyzer="char", min_df=2, ngram_range=(2, n), sublinear_tf=True)
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           min_df=2, ngram_range=(1, n), sublinear_tf=True)


def classifier(name, value):
    """实例化对比分类器：NB（平滑 alpha）、LR（L2 正则强度倒数 C）、线性 SVM（C，经 sigmoid 校准输出概率）。"""
    if name == "NB":
        return MultinomialNB(alpha=value)
    if name == "LR":
        return LogisticRegression(C=value, solver="liblinear", max_iter=500, random_state=42)
    # LinearSVC 无 predict_proba，用 CalibratedClassifierCV 包一层以统一输出概率供界面展示
    return CalibratedClassifierCV(LinearSVC(C=value, random_state=42), method="sigmoid", cv=3)


def tune(train):
    """在训练集内部执行分层分组三折交叉验证，每折独立拟合 TF-IDF 以严防词表与 IDF 信息泄漏。

    同时比较词级与字符级两类特征，以及 NB / LR / SVM 三种模型，各自在验证集平均 Macro-F1 上选优。
    """
    from sklearn.metrics import f1_score
    records = []
    # 特征配置：(类型, 最大 n)。词级走分词 tokens，字符级走清洗后未分词的 key
    features = [("word", 1), ("word", 2), ("char", 3), ("char", 5)]
    grid = {"NB": [0.1, 0.5, 1, 2], "LR": [0.1, 1, 10], "SVM": [0.1, 1, 10]}
    for fold, (fit, valid) in enumerate(split(train, 3, 43)):
        for kind, n in features:
            col = "tokens" if kind == "word" else "key"
            vec = vectorizer(kind, n)
            x = vec.fit_transform(fit[col])
            v = vec.transform(valid[col])
            for name, values in grid.items():
                for value in values:
                    model = classifier(name, value).fit(x, fit.label)
                    records.append(dict(model=name, feature=kind, n=n, param=value, fold=fold,
                        train=f1_score(fit.label, model.predict(x), average="macro"),
                        valid=f1_score(valid.label, model.predict(v), average="macro")))
            print("fold", fold, "feature", kind, "ngram", n, flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(OUT / "folds.csv", index=False)
    summary = scores.groupby(["model", "feature", "n", "param"], as_index=False).agg(
        train=("train", "mean"), valid=("valid", "mean"), std=("valid", "std"))
    summary.to_csv(OUT / "cv.csv", index=False)
    return summary.sort_values("valid", ascending=False)


def write_error_analysis(predictions):
    """汇总三模型误判：品类错误率、误判语言现象分布与代表性样例，供界面做系统性错误分析。"""
    p = predictions.copy()
    p["nb_err"] = (p.NB != p.label).astype(int)
    p["lr_err"] = (p.LR != p.label).astype(int)
    p["svm_err"] = (p.SVM != p.label).astype(int)
    p["all_err"] = ((p.NB != p.label) & (p.LR != p.label) & (p.SVM != p.label)).astype(int)
    # 三模型中至少两个判断不同即视为存在分歧
    p["disagree"] = (p[["NB", "LR", "SVM"]].nunique(axis=1) > 1).astype(int)
    # 按品类统计错误率，反映领域词汇与品类难度对情感识别的影响
    cat = p.groupby("cat").agg(n=("label", "size"), nb_err=("nb_err", "sum"),
                               lr_err=("lr_err", "sum"), svm_err=("svm_err", "sum"),
                               all_err=("all_err", "sum"))
    cat["nb_rate"] = (cat.nb_err / cat.n).round(4)
    cat["lr_rate"] = (cat.lr_err / cat.n).round(4)
    cat["svm_rate"] = (cat.svm_err / cat.n).round(4)
    cat = cat.sort_values("nb_rate", ascending=False).reset_index()

    both = p[p.all_err == 1].copy()

    def kind_of(text):
        # 依据语言现象打标签，同一条可能同时含多种现象，按优先级归入一类
        text = str(text)
        if re.search("但是|遗憾|可惜|不过|然而|虽说|虽然", text):
            return "转折/反讽"
        if re.search("不|没|没有|别|无", text):
            return "否定处理"
        if re.search("吧|哦|呢|啊|呀|啦", text):
            return "语气/口语"
        return "其他"

    both["kind"] = both.review.map(kind_of)

    def samples(sub, n=4):
        return [dict(cat=r.cat, text=str(r.review)[:80].strip(),
                     label=int(r.label), nb=int(r.NB), lr=int(r.LR), svm=int(r.SVM))
                for r in sub.head(n).itertuples()]

    result = dict(
        total=len(p), all_err=int(p.all_err.sum()), disagree=int(p.disagree.sum()),
        cats=cat.to_dict("records"), kinds=both.kind.value_counts().to_dict(),
        samples={k: samples(both[both.kind == k]) for k in ["转折/反讽", "否定处理"]},
    )
    (OUT / "error_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")


def write_mcnemar(predictions):
    """对三个模型在独立测试集上的预测做两两配对 McNemar 检验，判断正确率差异是否显著。

    检验基于同一批样本上两模型“对错配对”的不一致数：
    n01 = A 错 B 对，n10 = A 对 B 错。零假设为两者边际正确率相同（即 n01 与 n10 各占一半）。
    p 值用精确二项检验（小样本更稳健），同时给出带连续性校正的卡方统计量供参考。
    """
    from scipy.stats import binomtest

    truth = predictions.label
    models = ["NB", "LR", "SVM"]
    correct = {m: (predictions[m] == truth).to_numpy() for m in models}
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            ca, cb = correct[a], correct[b]
            n01 = int(((~ca) & cb).sum())   # A 错、B 对
            n10 = int((ca & (~cb)).sum())   # A 对、B 错
            discordant = n01 + n10
            p = float(binomtest(n01, discordant, 0.5).pvalue) if discordant else 1.0
            chi2 = ((abs(n01 - n10) - 1) ** 2) / discordant if discordant else 0.0
            pairs.append(dict(a=a, b=b, a_only=n10, b_only=n01,
                              n01=n01, n10=n10, chi2=round(chi2, 4),
                              p=round(p, 6), significant=bool(p < 0.05)))
    result = dict(alpha=0.05, pairs=pairs)
    (OUT / "mcnemar.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return result


def stability_check(data, configs, seeds=(42, 7, 13, 2024, 100)):
    """多种子划分稳定性评估：固定各模型已选定的最优特征与参数，在多个随机种子的分层分组划分上
    重复训练与评估，报告 Macro-F1 的均值、标准差与极值，检验结果是否依赖某一次幸运划分。

    这里不重复交叉验证选参（配置已由 tune 选定），每个种子只做一次拟合与评估，因此成本低、可独立运行。
    """
    from sklearn.metrics import f1_score

    rows = []
    for seed in seeds:
        tr, te = next(split(data, 5, seed))
        scores = {}
        for name in ["NB", "LR", "SVM"]:
            cfg = configs[name]
            kind, n, param = cfg["feature"], int(cfg["n"]), float(cfg["param"])
            col = "tokens" if kind == "word" else "key"
            vec = vectorizer(kind, n)
            x = vec.fit_transform(tr[col])
            model = classifier(name, param).fit(x, tr.label)
            pred = model.predict(vec.transform(te[col]))
            scores[name] = f1_score(te.label, pred, average="macro")
        rows.append(dict(seed=seed, train_n=len(tr), test_n=len(te), **scores))
        print("stability seed", seed, {k: round(v, 4) for k, v in scores.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stability.csv", index=False)
    summary = {}
    for name in ["NB", "LR", "SVM"]:
        vals = df[name].to_numpy()
        summary[name] = dict(mean=round(float(vals.mean()), 6),
                             std=round(float(vals.std(ddof=1)), 6),
                             min=round(float(vals.min()), 6),
                             max=round(float(vals.max()), 6),
                             values=[round(float(v), 6) for v in vals])
    result = dict(seeds=list(seeds), n_seeds=len(seeds), summary=summary,
                  runs=df.to_dict("records"))
    (OUT / "stability.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return result


def run_stability_only():
    """独立入口：复用已保存的最优配置与清洗数据，仅重跑多种子稳定性评估（不重新训练主模型）。"""
    OUT.mkdir(exist_ok=True)
    data, _ = prepare()
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
    configs = {name: metrics["reports"][name] for name in ["NB", "LR", "SVM"]}
    return stability_check(data, configs)


def main():
    """主入口：执行 80/20 留出划分、三折交叉验证选参、全量训练集重拟合、独立测试集评估并导出结果。"""
    OUT.mkdir(exist_ok=True)
    data, counts = prepare()
    # 五折分层分组划分取第 1 折作为约 20% 独立测试集（随机种子 42）
    train, test = next(split(data, 5, 42))
    data["split"] = np.where(data.index.isin(test.index), "test", "train")
    data[["cat", "label", "length", "group", "split"]].to_csv(OUT / "samples.csv", index=False)
    counts.update({"训练集": len(train), "测试集": len(test)})
    scores = tune(train)
    predictions = test[["cat", "review", "label"]].copy()
    reports = {}
    models = {}
    # 按验证集平均 Macro-F1 选取各自最优配置（含特征类型），在全部训练集上重拟合并一次性评估测试集
    for name in ["NB", "LR", "SVM"]:
        best = scores[scores.model.eq(name)].iloc[0]
        kind = best.feature
        col = "tokens" if kind == "word" else "key"
        vec = vectorizer(kind, int(best.n))
        x = vec.fit_transform(train[col])
        model = classifier(name, best.param).fit(x, train.label)
        pred = model.predict(vec.transform(test[col]))
        predictions[name] = pred
        reports[name] = dict(metrics=classification_report(test.label, pred, output_dict=True),
                             matrix=confusion_matrix(test.label, pred).tolist(),
                             feature=kind, n=int(best.n), param=float(best.param))
        models[name] = (vec, model)
        print(name, reports[name], flush=True)
    predictions.to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    report = dict(counts=counts, reports=reports)
    (OUT / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    joblib.dump(models, OUT / "models.joblib", compress=3)
    write_error_analysis(predictions)
    mc = write_mcnemar(predictions)
    print("McNemar 检验:", [(p["a"], p["b"], p["p"]) for p in mc["pairs"]], flush=True)
    # 复用本次选定的最优配置做多种子稳定性评估（不重复交叉验证选参）
    configs = {name: reports[name] for name in ["NB", "LR", "SVM"]}
    st = stability_check(data, configs)
    print("稳定性:", {k: (v["mean"], v["std"]) for k, v in st["summary"].items()}, flush=True)


if __name__ == "__main__":
    import sys
    if "--stability" in sys.argv:
        run_stability_only()
    else:
        main()
