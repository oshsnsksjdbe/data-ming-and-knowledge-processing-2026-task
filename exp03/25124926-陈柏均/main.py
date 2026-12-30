# 实验3 结果分析
# 读取 run_lab.py 跑出来的 outputs/model-ab，打印 A/B 两版的指标和错误样本
# 用法：python main.py
import json
import os
from collections import Counter

here = os.path.dirname(os.path.abspath(__file__))
run_dir = os.path.join(here, "..", "outputs", "model-ab")
data_dir = os.path.join(here, "..", "data")


def read_jsonl(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


# 把 lab.py 的报错按类型归一下类
def err_type(e):
    detail = e.get("detail") or []
    if isinstance(detail, str):
        detail = [detail]
    s = " ".join(str(x) for x in detail)
    kind = e.get("kind", "")
    if kind == "漏抽三元组":
        return "漏抽三元组"
    if kind == "漏抽实体":
        return "漏抽实体"
    if kind == "多抽实体":
        return "多抽实体"
    if kind == "Schema 不合格":
        return "Schema 不合格"
    if "关系不在课程字典内" in s:
        return "非法关系名"
    if "缺少证据" in s:
        return "缺少证据"
    if "证据没有逐字" in s or "证据没有同时包含" in s:
        return "证据不逐字"
    if "黄金集没有对应三元组" in s:
        return "黄金集里没有"
    return "其他"


def show_example(e):
    kind = e.get("kind", "")
    detail = e.get("detail")
    # 漏抽/多抽实体的 detail 是 [doc_id, para_id, ...]
    if kind in ("漏抽三元组", "漏抽实体", "多抽实体") and isinstance(detail, list):
        print("   ", " ".join(str(x) for x in detail))
        return
    p = e.get("prediction", {})
    issue = e.get("detail", "")
    if isinstance(issue, list):
        issue = "；".join(str(x) for x in issue)
    if "entity" in p:  # 实体行
        print("    %s %s  实体 %s [%s]  [%s]" % (
            p.get("doc_id", ""), p.get("para_id", ""), p.get("entity", ""),
            p.get("entity_type", ""), issue))
        return
    print("    %s %s  %s --%s--> %s  [%s]" % (
        p.get("doc_id", ""), p.get("para_id", ""), p.get("head", ""),
        p.get("relation", ""), p.get("tail", ""), issue))


def main():
    m = json.load(open(os.path.join(run_dir, "metrics.json"), encoding="utf-8"))
    errs = read_jsonl(os.path.join(run_dir, "errors.jsonl"))
    paras = {}
    for r in read_jsonl(os.path.join(data_dir, "paragraphs.jsonl")):
        paras[(r["doc_id"], r["para_id"])] = r["text"]

    print("模型实跑结果（A=基础提示词, B=强证据提示词）")
    for v in ("A", "B"):
        en, tr, dg = m[v]["entities"], m[v]["triples"], m[v]["diagnostics"]
        print("\n[%s]" % v)
        print("  实体   P=%.3f R=%.3f F1=%.3f" % (en["precision"], en["recall"], en["f1"]))
        print("  三元组 P=%.3f R=%.3f F1=%.3f" % (tr["precision"], tr["recall"], tr["f1"]))
        print("  非法关系率 %.1f%%  缺证据 %d  溯源未过 %d  Schema错 %d" % (
            dg["illegal_relation_rate"] * 100, dg["missing_evidence_count"],
            dg["ungrounded_count"], dg["schema_error_count"]))

    # 错误类型统计
    cnt = {"A": Counter(), "B": Counter()}
    for e in errs:
        if e.get("version") in cnt:
            cnt[e["version"]][err_type(e)] += 1
    print("\n错误类型统计")
    for k in sorted(set(cnt["A"]) | set(cnt["B"])):
        print("  %-12s A=%-4d B=%d" % (k, cnt["A"][k], cnt["B"][k]))

    # 每种错误类型挑一条看原文
    print("\n代表性错误样本")
    seen = set()
    n = 0
    for e in errs:
        k = err_type(e)
        if k in seen:
            continue
        seen.add(k)
        n += 1
        print("\n[%d] %s (版本 %s)" % (n, k, e.get("version")))
        show_example(e)
        p = e.get("prediction") or {}
        key = (p.get("doc_id"), p.get("para_id"))
        if key in paras:
            print("    原文:", paras[key][:180], "...")
        if n >= 5:
            break

    # 五个关系判别短练习的答案
    print("\n选择题答案：治疗, 抑制, 诱发, 突变, 无明确关系")
    print("第3条是被动语态，方向还是变体甲到病型乙；第5条是否定句，没有阳性关系。")

    # 5 条错误分析（写报告用的）
    print("\n5 条错误分析：")
    for i, line in enumerate(ERROR_NOTES, 1):
        print(" %d. %s" % (i, line))


ERROR_NOTES = [
    "B 版 Schema 漂移：18418018 p01 输出了英文关系名 treatment，类型也写成 drug/disease。",
    "A 版证据不逐字：19692680 p02 的 evidence 中间用 ... 省略，不是原文连续片段；B 版改成逐字引用后溯源未过从 43 降到 8。",
    "A 版过度推断：19692680 p03 把不良反应 rash or acne 抽成了 gefitinib 诱发 rash or acne。",
    "漏抽：17409866 p01 的 gefitinib 治疗 NSCLC，模型抽成了 gefitinib monotherapy / 全称，和标准答案对不上。",
    "实体写法不一致：标准答案写 NSCLC，模型写 non-small-cell lung cancer (NSCLC)，同时记漏抽和多抽。",
]


if __name__ == "__main__":
    main()
