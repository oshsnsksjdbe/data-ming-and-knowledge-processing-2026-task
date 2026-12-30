# 实验4 结果分析
# 读 outputs/lab4-reviewed 里的 metrics.json 和 logs.jsonl，打印双轨对比、排序变化和案例
# 用法：python main.py
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
run_dir = os.path.join(here, "..", "..", "..", "outputs", "lab4-reviewed")


def main():
    m = json.load(open(os.path.join(run_dir, "metrics.json"), encoding="utf-8"))
    logs = []
    for line in open(os.path.join(run_dir, "logs.jsonl"), encoding="utf-8"):
        if line.strip():
            logs.append(json.loads(line))

    print("题型分布:", m["question_counts"])
    print("\n双轨对比（A=普通RAG，B=知识辅助RAG）:")
    for t in ("baseline", "enhanced"):
        x = m["tracks"][t]
        r = x["evidence_recall_at_3"]
        a = x["answer_accuracy"]
        f = x["correct_refusal_rate"]
        print("  %-8s Recall@3=%.4f  回答准确率=%.4f (%d/%d)  正确拒答率=%.2f (%d/%d)" % (
            t, r["value"], a["value"], a["correct"], a["total"],
            f["value"], f["correct"], f["total"]))

    # 哪几题排序变了
    print("\n排序发生变化的题:")
    for row in logs:
        ca = [e["citation"] for e in row["tracks"]["baseline"]["evidence"]]
        cb = [e["citation"] for e in row["tracks"]["enhanced"]["evidence"]]
        if ca != cb:
            print("  %s %s" % (row["id"], row["question"]))
            print("     命中实体:", row["matched_entities"], " fallback:", row["fallback"])
            print("     A:", ca)
            print("     B:", cb)

    # 答错或拒答的题
    print("\n回答有问题的题（人工判分）:")
    for row in logs:
        for t in ("baseline", "enhanced"):
            x = row["tracks"][t]
            if row["kind"] != "unanswerable" and x.get("human_correct") is False:
                print("  %s %s 判错" % (row["id"], t))
            if row["kind"] == "unanswerable" and x.get("correct_refusal") is False:
                print("  %s %s 拒答失败" % (row["id"], t))

    print("\n3 个案例:")
    for i, note in enumerate(CASES, 1):
        print("  %d. %s" % (i, note))


CASES = [
    "没有改善（F05）：问药物丁的研究范围，参考答案 demo_04#p02 原本排第 1；命中三元组(药物丁,抑制,基因靶点丁)的是 demo_04#p01，被加 0.25 分顶到第 1，参考答案降到第 2。Recall@3 不变，回答也没变。",
    "负面干扰（F07）：问疾病戊的记录方法，参考答案是 demo_05#p02（问卷）；因为实体“疾病戊”命中 demo_05#p01 的三元组(药物戊,诱发,疾病戊)，p01 加分后升到第 1，把真正讲方法的 p02 压到第 2。",
    "拒答失败（U02）：问药物丁哪年完成人体试验，资料里没有。两路模型都回答了“资料未提及……年份；研究范围仅限体外细胞模型”，没有原样输出“资料不足，无法回答”，不算正确拒答，拒答率因此只有 0.75。",
]


if __name__ == "__main__":
    main()
