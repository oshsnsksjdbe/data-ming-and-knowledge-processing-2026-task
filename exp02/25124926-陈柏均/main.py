"""实验2 结果分析脚本：从 run_lab.py 的产物中提取报告所需的对照证据。

训练本身调用课程提供的 run_lab.py（未修改）：
    python run_lab.py train --train-csv ... --dev-csv ... --test-csv ... \
        --handoff .../window_5 --output-dir outputs/my-run --epochs 5

本脚本只做“读结果、算指标、挑样本”，不训练模型：
    python main.py --run-dir ../outputs/my-run --examples 5

输出内容：
1. 两组在测试集上的 Accuracy / Macro-F1 与差距；
2. 由混淆矩阵还原的每类 Precision / Recall，用来看模型偏向哪一类；
3. 对 errors.csv 里两组判断不一致的样本做 McNemar 精确检验，判断差距是否显著；
4. 按四类错误各挑一条代表性样本，供报告中引用原文。
"""

import argparse
import csv
import json
import math
from pathlib import Path

LABELS = ("negative", "positive")


def load_metrics(run_dir: Path) -> dict:
    """读取 run_lab.py 写出的 metrics.json。"""
    with (run_dir / "metrics.json").open(encoding="utf-8") as f:
        return json.load(f)


def load_errors(run_dir: Path) -> list:
    """读取 errors.csv：每行含 gold / A / B / title / text / oov_count。"""
    with (run_dir / "errors.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def per_class(confusion: list) -> dict:
    """混淆矩阵行是真实类别、列是预测类别，顺序为 负面、正面。

    [[tn, fp],
     [fn, tp]]
    """
    (tn, fp), (fn, tp) = confusion
    return {
        "negative": {"precision": tn / (tn + fn), "recall": tn / (tn + fp)},
        "positive": {"precision": tp / (tp + fp), "recall": tp / (tp + fn)},
        "predicted_negative": tn + fn,
        "predicted_positive": tp + fp,
    }


def mcnemar(errors: list) -> tuple:
    """配对检验：只统计两组判断不同的样本，用精确二项分布算双侧 p 值。

    b = 仅 A 错（B 对），c = 仅 B 错（A 对）。
    零假设：两种初始化没有差别，b 与 c 应各占一半。
    """
    b = sum(1 for r in errors if r["A"] != r["gold"] and r["B"] == r["gold"])
    c = sum(1 for r in errors if r["A"] == r["gold"] and r["B"] != r["gold"])
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(2 * tail, 1.0)


def pick_examples(errors: list, k: int = 5) -> list:
    """按四类错误各挑一条，避免 5 条样本全是同一种情况。

    优先级：仅A错 → 仅B错 → 正类被判负 → 负类被判正 → 其余。
    """
    buckets = {
        "仅A错(B对)": lambda r: r["A"] != r["gold"] and r["B"] == r["gold"],
        "仅B错(A对)": lambda r: r["A"] == r["gold"] and r["B"] != r["gold"],
        "都错-真正判负": lambda r: r["gold"] == "positive" and r["A"] == r["B"] == "negative",
        "都错-负真判正": lambda r: r["gold"] == "negative" and r["A"] == r["B"] == "positive",
    }
    picked, used = [], set()
    for name, cond in buckets.items():
        for row in errors:
            if cond(row) and row["text"] not in used:
                used.add(row["text"])
                picked.append((name, row))
                break
    rest = sorted(
        (r for r in errors if r["text"] not in used),
        key=lambda r: int(r["oov_count"]),
        reverse=True,
    )
    for row in rest:  # 不足 k 条时用未登录词最多的样本补齐
        if len(picked) >= k:
            break
        used.add(row["text"])
        picked.append(("补充-高OOV", row))
    return picked[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="实验2 结果对照分析")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "my-run",
        help="run_lab.py train 的输出目录，默认取本文件上一级的 outputs/my-run",
    )
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not (run_dir / "metrics.json").exists():
        raise SystemExit(f"找不到 {run_dir / 'metrics.json'}，请先运行 run_lab.py train")

    metrics = load_metrics(run_dir)
    errors = load_errors(run_dir)
    models = metrics["models"]

    print("=" * 68)
    print("数据规模:", metrics["counts"])
    print("训练轮数:", metrics["epochs"], " 随机种子:", metrics["seed"])
    print("=" * 68)

    print(f"\n{'模型':<12}{'最佳轮':>6}{'Accuracy':>11}{'Macro-F1':>11}")
    for name in ("A_random", "B_word2vec"):
        m = models[name]
        print(f"{name:<12}{m['best_dev_epoch']:>6}{m['accuracy']:>11.4f}{m['macro_f1']:>11.4f}")
    gap = models["A_random"]["macro_f1"] - models["B_word2vec"]["macro_f1"]
    print(f"\n测试集差值(A - B): {gap:+.4f}")

    print(f"\n{'模型':<12}{'负类P':>8}{'负类R':>8}{'正类P':>8}{'正类R':>8}{'预测为负':>9}")
    for name in ("A_random", "B_word2vec"):
        pc = per_class(models[name]["confusion_matrix"])
        print(
            f"{name:<12}"
            f"{pc['negative']['precision']:>8.3f}{pc['negative']['recall']:>8.3f}"
            f"{pc['positive']['precision']:>8.3f}{pc['positive']['recall']:>8.3f}"
            f"{pc['predicted_negative']:>9d}"
        )
    total = metrics["counts"]["test"]
    print(f"测试集真实负类条数: {models['A_random']['confusion_matrix'][0][0] + models['A_random']['confusion_matrix'][1][0]}"
          f" / 共 {total}")

    b, c, p = mcnemar(errors)
    print(f"\n配对检验: 仅A错={b}  仅B错={c}  不一致对={b + c}  McNemar 双侧 p={p:.4f}")
    print("解读: p<0.05 说明两组差异不能只用随机性解释")

    print(f"\n{'=' * 68}\n代表性错误样本（共 {len(errors)} 条错误/分歧）\n{'=' * 68}")
    for i, (kind, row) in enumerate(pick_examples(errors, args.examples), 1):
        text = " ".join(row["text"].split())[:200]
        print(f"\n[{i}] {kind} | gold={row['gold']} A={row['A']} B={row['B']} oov={row['oov_count']}")
        print(f"    标题: {row['title'][:60]}")
        print(f"    正文: {text}...")


if __name__ == "__main__":
    main()
