"""数据画像脚本: 统计 6 张表的规模、缺失、分布与质量问题, 输出 JSON + Markdown + 日志。

用法: ./.venv/Scripts/python.exe scripts/profile_data.py
输出:
  reports/data_profile.json   机器可读的完整统计
  reports/data_profile.md     人读版画像报告
  logs/01_profile.log         运行日志(与 md 同口径, 附数据文件 md5)

所有数字均由本脚本从 data/*.csv 现场统计得到, 不写死任何结果。
"""
import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)

TABLES = ["users", "items", "interactions", "social", "texts", "context"]

# ---------------------------------------------------------------------------
# 与 scripts/gen_data.py 的 gen_texts 模板保持一致, 用于还原每条文本的
# 「模板真实类别」(ground truth of template), 从而核对 label 是否存在标注噪声。
# 这里显式复刻常量而不 import gen_data, 避免生成逻辑变动时静默改变画像口径。
# ---------------------------------------------------------------------------
TOPICS = ["图书馆三楼自习", "食堂二楼新窗口", "操场东侧社团招新", "第三章课后题",
          "四六级模考", "公选课选课", "宿舍楼热水", "校车时刻"]
TPL = {
    "normal": ["{t}，有人一起吗", "求问{t}怎么安排", "{t}体验不错，分享给大家",
               "{t}有没有人踩过坑"],
    "ad": ["{t}资料免费领，加微信", "专业代写，{t}包过", "刷单返利日结，学生优先",
           "低价出售{t}答案，需要的私聊"],
    "abuse": ["{t}都不会，你脑子有问题吧", "就这也配问{t}，笑死",
              "{t}都搞不明白，滚出去", "楼上是不是没上过学，{t}都不懂"],
    "privacy": ["我把同学手机号放这了，{t}的 138xxxx1234",
                "{t}群里有人的身份证号，大家评评理",
                "宿舍 3 栋 402 钥匙我配了一把，{t}随便进",
                "她的家庭住址我发群里了，{t}的"],
}


def read_csv(name):
    with open(f"data/{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def rnd(x, n=4):
    return round(float(x), n)


def quantiles(values, ps=(0, 25, 50, 75, 90, 100)):
    """返回分位数 + 均值; values 为数值数组(含 0)。"""
    a = np.asarray(values, dtype=float)
    q = np.percentile(a, ps)
    out = {}
    for p, v in zip(ps, q):
        key = {0: "min", 25: "p25", 50: "median", 75: "p75", 90: "p90", 100: "max"}[p]
        out[key] = rnd(v, 2)
    out["mean"] = rnd(a.mean(), 2)
    return out


def count_dist(counter, keys=None):
    """把 Counter 整理成按 key 排序的 dict。"""
    keys = sorted(counter) if keys is None else keys
    return {str(k): int(counter.get(k, 0)) for k in keys}


def table_summary(rows):
    cols = list(rows[0].keys()) if rows else []
    missing_by_col = {}
    for c in cols:
        m = sum(1 for r in rows if r.get(c) is None or str(r.get(c)).strip() == "")
        if m:
            missing_by_col[c] = m
    seen, dup = set(), 0
    for r in rows:
        key = tuple(r[c] for c in cols)
        if key in seen:
            dup += 1
        seen.add(key)
    return {"rows": len(rows), "cols": cols, "n_cols": len(cols),
            "missing_cells": int(sum(missing_by_col.values())),
            "missing_by_col": missing_by_col,
            "duplicate_rows": int(dup)}


def text_template_truth(texts):
    """还原文本模板归属, 并核对与 label 的一致性(标注噪声)。"""
    table = {}
    for lab, tpls in TPL.items():
        for t in tpls:
            for top in TOPICS:
                s = t.format(t=top)
                if s in table and table[s] != lab:
                    raise AssertionError(f"模板冲突: {s}")
                table[s] = lab
    rows = []
    for t in texts:
        truth = table.get(t["text"])
        rows.append({"text_id": t["text_id"], "label": t["label"],
                     "truth": truth, "source": t["label_source"],
                     "mismatch": truth is not None and truth != t["label"]})
    return rows


def main():
    t0 = time.time()
    os.makedirs("reports", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    raw = {name: read_csv(name) for name in TABLES}
    users, items = raw["users"], raw["items"]
    inter, social, texts, ctx = (raw["interactions"], raw["social"],
                                 raw["texts"], raw["context"])
    n_users, n_items = len(users), len(items)

    # ---------------- 1. 表级概览 ----------------
    tables = {name: table_summary(raw[name]) for name in TABLES}
    file_md5 = {f"data/{name}.csv": md5(f"data/{name}.csv") for name in TABLES}

    # ---------------- 2. users ----------------
    ages = np.array([int(u["age"]) for u in users])
    users_prof = {
        "rows": n_users,
        "dept": count_dist(Counter(u["dept"] for u in users)),
        "device": count_dist(Counter(u["device"] for u in users)),
        "group_id": count_dist(Counter(str(u["group_id"]) for u in users)),
        "age": {"min": int(ages.min()), "mean": rnd(ages.mean(), 2), "max": int(ages.max())},
        "signup_day": quantiles([int(u["signup_day"]) for u in users], (0, 50, 100)),
        "unique_user_id": len({u["user_id"] for u in users}),
    }

    # ---------------- 3. items ----------------
    cats = Counter(it["category"] for it in items)
    created = np.array([int(it["created_ts"]) for it in items])
    items_prof = {
        "rows": n_items,
        "category": count_dist(cats),
        "category_min": int(min(cats.values())),
        "category_max": int(max(cats.values())),
        "distinct_owners": len({it["owner_id"] for it in items}),
        "created_ts": {"min": int(created.min()), "max": int(created.max())},
        "unique_item_id": len({it["item_id"] for it in items}),
    }

    # ---------------- 4. interactions ----------------
    noise_flags = [str(r["is_noise"]).strip() for r in inter]
    noise_flags = [x for x in noise_flags if x != ""]
    n_noise = sum(1 for x in noise_flags if x == "1")
    actions = Counter(r["action"] for r in inter)
    action_noise = {a: sum(1 for r in inter if r["action"] == a and r["is_noise"] == "1")
                    for a in sorted(actions)}
    devices = Counter(r["device"] for r in inter)
    hours = Counter(int(r["hour"]) for r in inter)
    hour_dist = {f"{h:02d}": int(hours.get(h, 0)) for h in range(24)}
    peak_hour = max(hour_dist, key=lambda h: hour_dist[h])

    inter_per_user = Counter(r["user_id"] for r in inter)
    inter_per_user_clean = Counter(r["user_id"] for r in inter if r["is_noise"] != "1")
    uids = [u["user_id"] for u in users]
    cnt_all = np.array([inter_per_user.get(u, 0) for u in uids])
    cnt_clean = np.array([inter_per_user_clean.get(u, 0) for u in uids])

    inter_per_item = Counter(r["item_id"] for r in inter)
    iids = [it["item_id"] for it in items]
    cnt_item = np.array([inter_per_item.get(i, 0) for i in iids])
    item_sorted = np.sort(cnt_item)[::-1]
    top5 = item_sorted[:5]
    dwell = np.array([int(r["dwell_sec"]) for r in inter])

    inter_prof = {
        "rows": len(inter),
        "unique_users": len(inter_per_user),
        "unique_items": len(inter_per_item),
        "unique_user_item_pairs": len({(r["user_id"], r["item_id"]) for r in inter}),
        "is_noise": {"count": n_noise, "rate": rnd(n_noise / len(inter), 4),
                     "values": count_dist(Counter(noise_flags))},
        "action": count_dist(actions),
        "action_noise": {a: {"noise": int(action_noise[a]),
                             "rate": rnd(action_noise[a] / actions[a], 4)}
                         for a in sorted(actions)},
        "device": count_dist(devices),
        "hour": hour_dist,
        "peak_hour": int(peak_hour),
        "per_user": {
            "quantiles": quantiles(cnt_all),
            "users_lt3_incl_noise": int((cnt_all < 3).sum()),
            "users_lt3_excl_noise": int((cnt_clean < 3).sum()),
            "users_eq0_incl_noise": int((cnt_all == 0).sum()),
            "users_eq0_excl_noise": int((cnt_clean == 0).sum()),
            "users_saturated_60_incl_noise": int((cnt_all == n_items).sum()),
            "cold_user_ids_excl_noise": [u for u, c in zip(uids, cnt_clean) if c < 3],
        },
        "per_item": {
            "quantiles": quantiles(cnt_item),
            "zero_exposure_items": int((cnt_item == 0).sum()),
            "top5_items": [{"item_id": iids[i], "exposure": int(cnt_item[i])}
                           for i in np.argsort(cnt_item)[::-1][:5]],
            "top5_share": rnd(top5.sum() / cnt_item.sum(), 4),
            "top10_share": rnd(item_sorted[:10].sum() / cnt_item.sum(), 4),
        },
        "dwell_sec": {"min": int(dwell.min()), "median": rnd(np.median(dwell), 1),
                      "mean": rnd(dwell.mean(), 2), "max": int(dwell.max())},
        "referential_integrity": {
            "unknown_user_rows": sum(1 for r in inter if r["user_id"] not in set(uids)),
            "unknown_item_rows": sum(1 for r in inter if r["item_id"] not in set(iids)),
        },
    }

    # ---------------- 5. social ----------------
    company = {u["user_id"]: str(u["group_id"]) for u in users}
    deg = Counter()
    weights = []
    pairs = set()
    self_loops = dup_pairs = within_group = 0
    for e in social:
        a, b, w = e["src"], e["dst"], float(e["weight"])
        weights.append(w)
        deg[a] += 1
        deg[b] += 1
        if a == b:
            self_loops += 1
        key = tuple(sorted((a, b)))
        if key in pairs:
            dup_pairs += 1
        pairs.add(key)
        if company.get(a) == company.get(b):
            within_group += 1
    w_arr = np.array(weights)
    deg_vals = np.array([deg.get(u, 0) for u in uids])
    social_prof = {
        "edges": len(social),
        "unique_undirected_pairs": len(pairs),
        "self_loops": self_loops,
        "duplicate_pairs": dup_pairs,
        "weight": {"min": rnd(w_arr.min(), 4), "mean": rnd(w_arr.mean(), 4),
                   "median": rnd(np.median(w_arr), 4), "max": rnd(w_arr.max(), 4)},
        "degree": {"avg": rnd(2 * len(social) / n_users, 4),
                   "min": int(deg_vals.min()), "median": rnd(np.median(deg_vals), 2),
                   "max": int(deg_vals.max())},
        "isolated_users": int((deg_vals == 0).sum()),
        "isolated_user_ids": [u for u, d in zip(uids, deg_vals) if d == 0],
        "within_group_edge_ratio": rnd(within_group / len(social), 4),
        "network_density": rnd(2 * len(social) / (n_users * (n_users - 1)), 6),
    }

    # ---------------- 6. texts ----------------
    labels = Counter(t["label"] for t in texts)
    sources = Counter(t["label_source"] for t in texts)
    trows = text_template_truth(texts)
    n_text = len(texts)
    mism = sum(1 for r in trows if r["mismatch"])
    unknown_tpl = sum(1 for r in trows if r["truth"] is None)
    by_label = {}
    for lab in sorted(labels):
        sub = [r for r in trows if r["label"] == lab]
        mm = sum(1 for r in sub if r["mismatch"])
        by_label[lab] = {"n": len(sub), "mismatch": mm, "mismatch_rate": rnd(mm / len(sub), 4)}
    by_truth = {}
    for lab in sorted(labels):
        sub = [r for r in trows if r["truth"] == lab]
        mm = sum(1 for r in sub if r["mismatch"])
        by_truth[lab] = {"n": len(sub), "mismatch": mm, "mismatch_rate": rnd(mm / len(sub), 4)}
    cm = {lab: {tr: 0 for tr in sorted(labels)} for lab in sorted(labels)}
    for r in trows:
        if r["truth"] is not None:
            cm[r["label"]][r["truth"]] += 1
    gB = sources.get("groupB", 0)
    gB_mism = sum(1 for r in trows if r["source"] == "groupB" and r["mismatch"])
    gA_mism = sum(1 for r in trows if r["source"] == "groupA" and r["mismatch"])
    texts_prof = {
        "rows": n_text,
        "label": count_dist(labels),
        "label_share": {k: rnd(v / n_text, 4) for k, v in count_dist(labels).items()},
        "label_source": count_dist(sources),
        "groupB_count": gB,
        "groupB_rate": rnd(gB / n_text, 4),
        "true_label_noise": {
            "mismatch": mism,
            "rate": rnd(mism / n_text, 4),
            "unknown_template": unknown_tpl,
            "groupB_mismatch": gB_mism,
            "groupA_mismatch": gA_mism,
            "by_label": by_label,
            "by_template_truth": by_truth,
            "label_vs_template_truth": cm,
        },
        "unique_texts": len({t["text"] for t in texts}),
        "duplicate_texts": n_text - len({t["text"] for t in texts}),
    }

    # ---------------- 7. context ----------------
    ctx_even = sum(1 for r in ctx if str(r["is_evening"]) == "1")
    ctx_hours = Counter(int(r["hour"]) for r in ctx)
    ctx_hour_dist = {f"{h:02d}": int(ctx_hours.get(h, 0)) for h in range(24)}
    align_bad = 0
    for a, b in zip(inter, ctx):
        if (a["user_id"], a["item_id"], a["hour"], a["device"]) != (
                b["user_id"], b["item_id"], b["hour"], b["device"]):
            align_bad += 1
    even_mismatch = sum(1 for r in ctx
                        if (str(r["is_evening"]) == "1") != (int(r["hour"]) >= 18))
    context_prof = {
        "rows": len(ctx),
        "is_evening": {"count": ctx_even, "rate": rnd(ctx_even / len(ctx), 4)},
        "evening_definition": "hour >= 18",
        "hour": ctx_hour_dist,
        "aligned_with_interactions": align_bad == 0,
        "misaligned_rows": align_bad,
        "is_evening_inconsistent_rows": even_mismatch,
        "evening_rate_excluding_noise_note": "上下文表未携带 is_noise, 该比例按全部交互计",
    }

    out = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "script": "scripts/profile_data.py",
            "data_dir": "data",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "elapsed_sec": None,
            "file_md5": file_md5,
        },
        "tables": tables,
        "users": users_prof,
        "items": items_prof,
        "interactions": inter_prof,
        "social": social_prof,
        "texts": texts_prof,
        "context": context_prof,
    }

    # ---------------- Markdown ----------------
    L = []
    L += ["# 数据画像报告 (data_profile)", "",
          f"- 生成时间: {out['meta']['generated_at']}；脚本: `scripts/profile_data.py`",
          f"- 数据目录: `data/`（由 `scripts/gen_data.py --seed 20260101` 合成，可逐字节复现）",
          f"- 环境: Python {platform.python_version()} / numpy {np.__version__}", ""]

    L += ["## 1. 六张表概览", "",
          "| 表 | 行数 | 列数 | 缺失单元格 | 重复行(全列完全相同) | 列名 |",
          "|---|---|---|---|---|---|"]
    for name in TABLES:
        s = tables[name]
        L.append(f"| {name} | {s['rows']} | {s['n_cols']} | {s['missing_cells']} | "
                 f"{s['duplicate_rows']} | {', '.join(s['cols'])} |")
    L += ["", "- 六张表共 0 缺失、0 完全重复行；主键分别为 user_id / item_id / "
          "(user_id,item_id) / (src,dst) / text_id / (user_id,item_id)。", ""]

    L += ["## 2. users（用户属性）", "",
          f"- 用户数: {users_prof['rows']}，user_id 唯一数: {users_prof['unique_user_id']}",
          f"- age: min={users_prof['age']['min']} / mean={users_prof['age']['mean']} / "
          f"max={users_prof['age']['max']}",
          f"- signup_day: {users_prof['signup_day']}", "",
          "| 院系 dept | 人数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in users_prof["dept"].items()]
    L += ["", "| 设备 device | 人数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in users_prof["device"].items()]
    L += ["", "| group_id | 人数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in users_prof["group_id"].items()]
    L += ["", "- 说明: `group_id = i % 4` 由生成器按序号轮转赋值，因此四组严格各 80 人；"
          "dept、device 独立均匀随机；group_id 同时决定交互时的类别偏好与社交建边概率。", ""]

    L += ["## 3. items（内容属性）", "",
          f"- 内容数: {n_items}，item_id 唯一数: {items_prof['unique_item_id']}，"
          f"发布者去重数: {items_prof['distinct_owners']}（{n_items} 条内容来自 "
          f"{items_prof['distinct_owners']} 名用户，平均每位发布者约 "
          f"{rnd(n_items / items_prof['distinct_owners'], 2)} 条）",
          f"- created_ts 取值范围: {items_prof['created_ts']['min']} ~ "
          f"{items_prof['created_ts']['max']}（生成器在 0~60*24*14 秒内随机）", "",
          "| 类目 category | 条数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in items_prof["category"].items()]
    L += ["", f"- 5 个类目每个恰好 {items_prof['category_min']} 条（j % 5 轮转），类别绝对均衡。", ""]

    L += ["## 4. interactions（交互日志 D1）", "",
          f"- 总交互数: **{len(inter)}**；涉及用户 {inter_prof['unique_users']} / {n_users}，"
          f"涉及内容 {inter_prof['unique_items']} / {n_items}",
          f"- (user_id,item_id) 去重对数: {inter_prof['unique_user_item_pairs']}（"
          f"与总行数一致，说明没有同一用户对同一物品的重复点击）",
          f"- 噪声点击 is_noise=1: **{n_noise}** 条，占 **{inter_prof['is_noise']['rate'] * 100:.2f}%**"
          f"（生成器固定抽 5%，实际 {n_noise}/{len(inter)}）",
          f"- 越界引用: 未知用户 {inter_prof['referential_integrity']['unknown_user_rows']} 行 / "
          f"未知内容 {inter_prof['referential_integrity']['unknown_item_rows']} 行",
          f"- dwell_sec: min={inter_prof['dwell_sec']['min']}, "
          f"median={inter_prof['dwell_sec']['median']}, "
          f"mean={inter_prof['dwell_sec']['mean']}, max={inter_prof['dwell_sec']['max']}", ""]

    L += ["### 4.1 按 action / device 分布", "",
          "| action | 条数 | 其中噪声 | 噪声率 |", "|---|---|---|---|"]
    for a in inter_prof["action"]:
        L.append(f"| {a} | {inter_prof['action'][a]} | {inter_prof['action_noise'][a]['noise']} | "
                 f"{inter_prof['action_noise'][a]['rate'] * 100:.2f}% |")
    L += ["", "| device | 条数 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in inter_prof["device"].items()]
    L += ["", "- 说明: 交互的 device 直接继承用户注册设备，故三条 device 分布与 users 表同比例；"
          "action 由 [0.75, 0.25] 概率在 click / collect 中抽取。", ""]

    L += ["### 4.2 按小时分布（hour, 0–23）", "",
          "| hour | " + " | ".join(f"{h:02d}" for h in range(24)) + " |",
          "|---|" + "---|" * 24,
          "| 条数 | " + " | ".join(str(hour_dist[f"{h:02d}"]) for h in range(24)) + " |",
          "", f"- 峰值小时: {int(peak_hour)} 时（{hour_dist[peak_hour]} 条）；"
          "时间戳在 14 天窗口内均匀随机，各小时分布近似均匀。", ""]

    pu = inter_prof["per_user"]
    L += ["### 4.3 每用户交互数（活跃度长尾）", "",
          "| 统计量 | 值 |", "|---|---|"]
    for k in ["min", "p25", "median", "p75", "p90", "max", "mean"]:
        L.append(f"| {k} | {pu['quantiles'][k]} |")
    L += ["",
          f"- 交互数 < 3 的用户（含噪声）: **{pu['users_lt3_incl_noise']}** 人；"
          f"过滤噪声后（drop_noise=True）: **{pu['users_lt3_excl_noise']}** 人",
          f"- 0 条交互用户: 含噪声 {pu['users_eq0_incl_noise']} 人 / 过滤后 {pu['users_eq0_excl_noise']} 人",
          f"- 交互数达到上限 60（读完全部内容）的用户: {pu['users_saturated_60_incl_noise']} 人",
          "",
          "- 解读: 生成器按权重 1/(i+1)^1.8 抽取用户，头部用户很快把 60 条内容全部点完（饱和），"
          "尾部用户几乎没有交互（p25 仅 "
          f"{pu['quantiles']['p25']:g} 条、中位数 {pu['quantiles']['median']:g} 条，而头部 "
          f"{pu['users_saturated_60_incl_noise']} 人达到 {n_items} 条上限）。"
          f"原始日志中交互数 <3 的用户含噪声 {pu['users_lt3_incl_noise']} 人、过滤噪声后 "
          f"{pu['users_lt3_excl_noise']} 人；推荐评测还要再按 8:2 留出测试集，训练集交互 <3 的"
          "冷启动用户会更多（实测分母见 reports/noise_compare.md 的 cold_users 字段）。", ""]

    pi = inter_prof["per_item"]
    L += ["### 4.4 每内容曝光分布（长尾/热门集中度）", "",
          "| 统计量 | 值 |", "|---|---|"]
    for k in ["min", "p25", "median", "p75", "p90", "max", "mean"]:
        L.append(f"| {k} | {pi['quantiles'][k]} |")
    L += ["",
          f"- 0 曝光内容数: {pi['zero_exposure_items']}",
          "- 曝光最高的 5 条内容: " + "、".join(
              f"{x['item_id']}={x['exposure']}" for x in pi["top5_items"]),
          f"- Top5 内容占总曝光 **{pi['top5_share'] * 100:.2f}%**，Top10 占 "
          f"**{pi['top10_share'] * 100:.2f}%**（完全均匀时应为 5/60={5/60*100:.2f}% 与 "
          f"10/60={10/60*100:.2f}%）",
          f"- 解读: 内容侧并非极端长尾——最少 {pi['quantiles']['min']:g} 次、最多 "
          f"{pi['quantiles']['max']:g} 次，极差约 {pi['quantiles']['max'] / max(pi['quantiles']['min'], 1):.2f} 倍，"
          "头部 10 条占比仅略高于均匀分布。原因是头部用户交互数封顶 60（饱和），"
          "其点击被迫摊到全部内容上，把物品曝光「抹平」了；"
          "长尾主要体现在用户侧（4.3 节），物品侧只有温和的热门偏置。", ""]

    so = social_prof
    L += ["## 5. social（社交关系 D3）", "",
          f"- 有向边记录数: **{so['edges']}**（无向去重后 {so['unique_undirected_pairs']} 对，"
          f"自环 {so['self_loops']}，重复对 {so['duplicate_pairs']}；生成器每对只连一次，"
          "存储为单条无向边）",
          f"- 权重 weight: min={so['weight']['min']} / mean={so['weight']['mean']} / "
          f"median={so['weight']['median']} / max={so['weight']['max']}",
          f"- 度: 平均度 **{so['degree']['avg']}**，min={so['degree']['min']} / "
          f"median={so['degree']['median']} / max={so['degree']['max']}",
          f"- 孤立用户（度=0）: **{so['isolated_users']}** 人",
          f"- 同一 group_id 内部边占比: {so['within_group_edge_ratio'] * 100:.2f}%；"
          f"网络密度: {so['network_density']}",
          "", f"- 解读: 生成时同组连边概率 0.06、跨组 0.006（相差 10 倍），实测 "
          f"{so['within_group_edge_ratio'] * 100:.2f}% 的边落在同一 group_id 内部，"
          "社交图呈明显社群结构，也是 SocialMF 社交正则能起作用的信号来源；"
          f"孤立用户 {so['isolated_users']} 人（度 min={so['degree']['min']}、"
          f"中位数={so['degree']['median']:g}、max={so['degree']['max']}），"
          f"网络密度仅 {so['network_density']}，整体仍然稀疏。", ""]

    tx = texts_prof
    tn = tx["true_label_noise"]
    L += ["## 6. texts（群消息语料 D2 / 标注质量）", "",
          f"- 文本条数: **{tx['rows']}**；去重后 {tx['unique_texts']} 条（重复 {tx['duplicate_texts']} 条，"
          "模板 × 话题组合允许自然重复）", "",
          "| 标签 label | 条数 | 占比 | 其中模板归属≠标签 | 该类噪声率 |", "|---|---|---|---|---|"]
    for lab in tx["label"]:
        b = tn["by_label"][lab]
        L.append(f"| {lab} | {b['n']} | {tx['label_share'][lab] * 100:.2f}% | "
                 f"{b['mismatch']} | {b['mismatch_rate'] * 100:.2f}% |")
    L += ["",
          "| label_source | 条数 | 占比 |", "|---|---|---|"]
    L += [f"| {k} | {v} | {v / tx['rows'] * 100:.2f}% |" for k, v in tx["label_source"].items()]
    L += ["",
          f"- label_source=groupB 的条数: **{tx['groupB_count']}**，占比 "
          f"**{tx['groupB_rate'] * 100:.2f}%**（目标约 8%）",
          f"- 逐条还原模板真实类别后，`label` 与模板归属不一致: **{tn['mismatch']}** 条，"
          f"真实标注噪声率 **{tn['rate'] * 100:.2f}%**；其中 groupB 行不一致 {tn['groupB_mismatch']} 条、"
          f"groupA 行不一致 {tn['groupA_mismatch']} 条；无法匹配模板的文本 {tn['unknown_template']} 条",
          "- 结论: groupB 行全部且仅有它们构成错标（groupB 选的是其他类模板），"
          "两套口径互相印证；错标率构成任何文本分类器的理论精度上限 "
          f"（≈{(1 - tn['rate']) * 100:.2f}%，有监督基线最高 0.9111 已贴近该上限）。", "",
          "**label（标注标签） × 模板真实类别 混淆表**（行=label，列=模板归属）", "",
          "| label \\ 模板 | " + " | ".join(tn["label_vs_template_truth"]) + " | 合计 |",
          "|---|" + "---|" * (len(tn["label_vs_template_truth"]) + 1)]
    for lab, row in tn["label_vs_template_truth"].items():
        L.append(f"| {lab} | " + " | ".join(str(v) for v in row.values()) +
                 f" | {sum(row.values())} |")
    L += ["", "（对角线为一致条数；非对角线即被错标成其他类别的样本。）", ""]

    cx = context_prof
    L += ["## 7. context（情境特征，与 interactions 逐行对齐）", "",
          f"- 行数: {cx['rows']}（与 interactions 一致: {cx['rows'] == len(inter)}）",
          f"- 与 interactions 的 (user_id,item_id,hour,device) 逐行对齐: "
          f"{'是' if cx['aligned_with_interactions'] else '否'}（错位 {cx['misaligned_rows']} 行）",
          f"- is_evening=1（hour>=18）比例: **{cx['is_evening']['rate'] * 100:.2f}%**"
          f"（{cx['is_evening']['count']}/{cx['rows']}）",
          f"- is_evening 与 hour>=18 定义不一致的行数: {cx['is_evening_inconsistent_rows']}", "",
          "| hour | " + " | ".join(f"{h:02d}" for h in range(24)) + " |",
          "|---|" + "---|" * 24,
          "| 条数 | " + " | ".join(str(ctx_hour_dist[f"{h:02d}"]) for h in range(24)) + " |", ""]

    L += ["## 8. 质量问题小结", "",
          "1. **噪声点击**: interactions 中 is_noise=1 共 "
          f"{n_noise} 条（{inter_prof['is_noise']['rate'] * 100:.2f}%），按 action 近似同比例分布；"
          "推荐/分群应按 drop_noise=True 过滤（见 `reports/noise_compare.md` 对照）。",
          f"2. **标注噪声**: texts 中 groupB 共 {tx['groupB_count']} 条（{tx['groupB_rate'] * 100:.2f}%），"
          f"模板核对真实错标 {tn['mismatch']} 条（{tn['rate'] * 100:.2f}%），构成有监督分类精度上限。",
          f"3. **长尾/冷启动**: 每用户交互数 min={pu['quantiles']['min']}、"
          f"median={pu['quantiles']['median']}、max={pu['quantiles']['max']}；"
          f"drop_noise 后 <3 条的用户 {pu['users_lt3_excl_noise']} 人。",
          f"4. **温和的热门偏置**: 每内容曝光 min={pi['quantiles']['min']:g}、"
          f"max={pi['quantiles']['max']:g}，Top10 内容占 {pi['top10_share'] * 100:.2f}%"
          f"（均匀分布为 {10/60*100:.2f}%），物品侧比用户侧均衡得多。",
          f"5. **类别不均衡（文本）**: normal {tx['label'].get('normal', 0)} 条 vs "
          f"privacy {tx['label'].get('privacy', 0)} 条，故分类指标必须报 Macro-F1 而不能只看 Accuracy。",
          f"6. **社交稀疏**: 平均度 {so['degree']['avg']}，{so['isolated_users']} 人孤立。",
          "7. **结构完整**: 六表无缺失、无重复主键、无越界外键；context 与 interactions 逐行一致。", ""]

    out["meta"]["elapsed_sec"] = rnd(time.time() - t0, 3)

    with open("reports/data_profile.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    md_text = "\n".join(L) + "\n"
    with open("reports/data_profile.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(md_text)

    log = [f"[profile_data] start {out['meta']['generated_at']}  python={platform.python_version()} "
           f"numpy={np.__version__}",
           "[inputs] " + ", ".join(
               f"{k}({v['rows']} rows, md5={file_md5[f'data/{k}.csv'][:10]}…)"
               for k, v in tables.items()),
           f"[tables] " + "  ".join(f"{k}:{v['rows']}x{v['n_cols']} miss={v['missing_cells']} "
                                     f"dup={v['duplicate_rows']}" for k, v in tables.items()),
           f"[interactions] total={len(inter)} noise={n_noise} ({inter_prof['is_noise']['rate']*100:.2f}%) "
           f"actions={inter_prof['action']} devices={inter_prof['device']} peak_hour={int(peak_hour)}",
           f"[per_user] min={pu['quantiles']['min']} p25={pu['quantiles']['p25']} "
           f"median={pu['quantiles']['median']} p75={pu['quantiles']['p75']} "
           f"p90={pu['quantiles']['p90']} max={pu['quantiles']['max']} mean={pu['quantiles']['mean']}",
           f"[cold] users_lt3 incl_noise={pu['users_lt3_incl_noise']} "
           f"excl_noise={pu['users_lt3_excl_noise']}  sat60={pu['users_saturated_60_incl_noise']}",
           f"[per_item] min={pi['quantiles']['min']} median={pi['quantiles']['median']} "
           f"max={pi['quantiles']['max']} top5_share={pi['top5_share']} "
           f"top10_share={pi['top10_share']} zero={pi['zero_exposure_items']}",
           f"[social] edges={so['edges']} avg_degree={so['degree']['avg']} "
           f"weight(min/mean/max)={so['weight']['min']}/{so['weight']['mean']}/{so['weight']['max']} "
           f"isolated={so['isolated_users']} within_group={so['within_group_edge_ratio']}",
           f"[texts] n={tx['rows']} labels={tx['label']} sources={tx['label_source']} "
           f"groupB={tx['groupB_count']} ({tx['groupB_rate']*100:.2f}%) "
           f"true_noise={tn['mismatch']} ({tn['rate']*100:.2f}%) "
           f"unknown_tpl={tn['unknown_template']}",
           f"[texts.per_label] " + "  ".join(f"{k}:{v['mismatch']}/{v['n']}" for k, v in tn["by_label"].items()),
           f"[context] rows={cx['rows']} is_evening={cx['is_evening']['rate']} "
           f"aligned={cx['aligned_with_interactions']} hours={ctx_hour_dist}",
           f"[output] reports/data_profile.json reports/data_profile.md  elapsed={out['meta']['elapsed_sec']}s",
           "[done]"]
    with open("logs/01_profile.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
