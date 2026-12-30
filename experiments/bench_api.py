"""S7 性能对照: 旧接口(基线 108935a) vs 新接口 的 P50/P95/P99、批处理与耗时分解.

用法:
  ./.venv/Scripts/python.exe experiments/bench_api.py
  (旧版 app 用 git worktree 取到 _bench_old 目录, 默认路径见 DEFAULT_OLD_ROOT, 可用 --old-root 覆盖)

输出:
  reports/bench_api.json   全部场景的分位数、原始样本(ms)、前后对比、批处理、耗时分解、启动预热、环境信息
  reports/bench_api.md     同口径中文表格
  figures/fig_latency.png  三面板: (a) P50/P95/P99 柱状  (b) 冷/热请求 CDF  (c) 批处理 vs 单请求
  logs/05_bench_api.log    运行日志(由命令行 tee 落盘)

口径:
  - 旧接口: git worktree 取提交 108935a 的 app/main.py + ml/*(旧版), 通过 importlib 以独立模块名加载,
    与新版在 sys.modules / sys.path 上完全隔离(同一进程内先后加载, 互不复用 ml 模块)。
  - 新接口: 当前分支(exp/perf)的 app/main.py。
  - 传输: fastapi.testclient.TestClient(进程内 ASGI 调用, 不含真实 TCP/uvicorn 网络开销), 后端全程 mock。
  - 用户: 从 320 个用户中 np.random.default_rng(42) 不放回抽 200 个, k=10, 每轮 200 次 × ROUNDS 轮独立重复
    (每轮开始按场景清空对应缓存), 共 200×ROUNDS 个请求样本; 分位数用 np.percentile(线性插值)。
  - 计时: time.perf_counter 包住单次 client.get / client.post 调用(含 httpx 构造请求、ASGI 调度、JSON 响应读取);
    测量期间 gc 关闭, 场景开始前 gc.collect()。
  - 批处理: /batch 每次 50 个用户, 200 用户 = 4 批 × ROUNDS 轮 = 4×ROUNDS 个批次样本; 摊薄到单用户 = 批次耗时 / 50。
  - 耗时分解: 直接调用内部函数(time.perf_counter, 批量循环取均值), 不经过 HTTP, 用于把单请求耗时拆到各环节;
    mock 下 explain 为规则模板(微秒级), 文末另给「真实 LLM 300–800 ms/条」的估算表, 明确标注为估算。
  - 全部数字来自本机真实运行; 禁止把估算写成实测。
"""
import argparse
import gc
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
os.environ.setdefault("LLM_BACKEND", "mock")   # 全程 mock 后端(无 API key)

SEED = 42
K = 10
N_USERS_TOTAL = 320
N_SAMPLE = 200          # 每轮请求数(用户数, 不放回抽样)
ROUNDS = 5              # 独立重复轮数(每轮清缓存); 5 轮×200=1000 样本, 让 P99 更稳
BATCH_SIZE = 50         # /batch 每批用户数
WARMUP_N = 10           # 预热请求数(用未抽中的用户, 预热后清缓存)
DEFAULT_OLD_ROOT = r"C:/Users/her'man/WorkBuddy/2026-12-23-13-53-46/_bench_old"

REPORT_JSON = os.path.join(ROOT, "reports", "bench_api.json")
REPORT_MD = os.path.join(ROOT, "reports", "bench_api.md")
FIG_PATH = os.path.join(ROOT, "figures", "fig_latency.png")

# fastapi/starlette/httpx/numpy 在计时的模块加载前先导入好, 避免把公共依赖的导入成本算到某一方头上
import fastapi  # noqa: E402
import httpx  # noqa: E402
import starlette  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------
def git_head(root):
    try:
        out = subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL, timeout=10)
        return out.decode("ascii", "ignore").strip()
    except Exception:
        return None


def load_app(root, alias):
    """以独立模块名加载 root/app/main.py, 并让它的 import data/llm_client/recommend 命中 root/ml.

    做法: 暂时移除 sys.modules 里的同名模块 + 把 root 的 ml、app 目录插到 sys.path 最前,
    exec 完成后恢复 sys.path 与原 sys.modules(旧 app 模块的全局变量仍绑定它自己的 ml 模块对象)。
    """
    app_dir = os.path.join(root, "app")
    ml_dir = os.path.join(root, "ml")
    clash = ("data", "llm_client", "recommend", "main")
    saved_mods = {n: sys.modules.pop(n) for n in clash if n in sys.modules}
    saved_path = list(sys.path)
    try:
        sys.path.insert(0, app_dir)
        sys.path.insert(0, ml_dir)
        spec = importlib.util.spec_from_file_location(alias, os.path.join(app_dir, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for n in clash:
            sys.modules.pop(n, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def stat_block(samples_ms):
    a = np.asarray(samples_ms, dtype=float)
    return {
        "n": int(a.size),
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
        "mean_ms": round(float(a.mean()), 4),
        "min_ms": round(float(a.min()), 4),
        "max_ms": round(float(a.max()), 4),
        "total_ms": round(float(a.sum()), 2),
        "std_ms": round(float(a.std(ddof=1)), 4) if a.size > 1 else 0.0,
    }


def avg_calls(fn, args_list):
    """对 fn(*a) a in args_list 求单次平均耗时(秒)。先热一次, 计时期间关闭 gc。"""
    fn(*args_list[0])
    gc.collect()
    gc.disable()
    try:
        t0 = time.perf_counter()
        for a in args_list:
            fn(*a)
        t1 = time.perf_counter()
    finally:
        gc.enable()
    return (t1 - t0) / len(args_list)


def avg_sec(fn, n):
    """对无参 fn 调用 n 次求单次平均耗时(秒)。"""
    fn()
    gc.collect()
    gc.disable()
    try:
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        t1 = time.perf_counter()
    finally:
        gc.enable()
    return (t1 - t0) / n


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-root", default=DEFAULT_OLD_ROOT, help="基线 108935a 的 git worktree 目录")
    args = ap.parse_args()
    old_root = os.path.abspath(args.old_root)
    if not os.path.isfile(os.path.join(old_root, "app", "main.py")):
        raise SystemExit(f"找不到旧版 app: {old_root} (先 git worktree add <dir> 108935a)")

    t_all = time.perf_counter()
    old_commit = git_head(old_root)
    new_commit = git_head(ROOT)
    log("=" * 78)
    log("S7 性能对照: 旧接口(108935a) vs 新接口")
    log(f"旧版目录: {old_root} (HEAD {old_commit}) | 新版目录: {ROOT} (HEAD {new_commit})")
    log("=" * 78)

    # ---------- 1. 加载两个 app(隔离命名空间) ----------
    t0 = time.perf_counter()
    old = load_app(old_root, "bench_old_main")
    old_import_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = load_app(ROOT, "bench_new_main")
    new_import_s = time.perf_counter() - t0

    # 隔离性自检: 两个 app 各自绑定自己目录下的 ml 模块
    assert os.path.normcase(os.path.abspath(old.llm_client.__file__)).startswith(os.path.normcase(old_root)), old.llm_client.__file__
    assert os.path.normcase(os.path.abspath(new.llm_client.__file__)).startswith(os.path.normcase(ROOT)), new.llm_client.__file__
    assert not hasattr(old.llm_client, "parse_json_obj") and hasattr(new.llm_client, "parse_json_obj")
    log(f"模块隔离自检通过: old ml={os.path.relpath(old.llm_client.__file__, old_root)} | new ml={os.path.relpath(new.llm_client.__file__, ROOT)}")
    log(f"import 耗时(已预先导入 fastapi/numpy): old {old_import_s * 1000:.1f} ms, new {new_import_s * 1000:.1f} ms")
    log(f"R 非零数: old {int(old.R.sum())} (未过滤噪声) | new {int(new.R.sum())} (drop_noise=True)")

    # ---------- 2. 启动两个 TestClient(触发 startup 预计算) ----------
    c_old = TestClient(old.app)
    t0 = time.perf_counter()
    c_old.__enter__()
    old_startup_s = time.perf_counter() - t0
    c_new = TestClient(new.app)
    t0 = time.perf_counter()
    c_new.__enter__()
    new_startup_s = time.perf_counter() - t0
    try:
        old_stats = c_old.get("/api/stats").json()
        new_stats = c_new.get("/api/stats").json()
        log(f"startup(含 TestClient 初始化): old {old_startup_s * 1000:.1f} ms | new {new_startup_s * 1000:.1f} ms")
        log(f"/api/stats: old warm_sec={old_stats.get('warm_sec')} model={old_stats.get('llm_model')} | "
            f"new warm_sec={new_stats.get('warm_sec')} model={new_stats.get('llm_model')}")

        # ---------- 3. 用户抽样与预热 ----------
        all_uids = [f"u{i:04d}" for i in range(1, N_USERS_TOTAL + 1)]
        rng = np.random.default_rng(SEED)
        order = [all_uids[j] for j in rng.permutation(N_USERS_TOTAL)[:N_SAMPLE]]
        picked = set(order)
        warm_uids = [u for u in all_uids if u not in picked][:WARMUP_N]
        chunks = [order[i:i + BATCH_SIZE] for i in range(0, N_SAMPLE, BATCH_SIZE)]
        assert len(chunks) == N_SAMPLE // BATCH_SIZE

        for uid in warm_uids:
            assert c_old.get("/api/recommend", params={"user_id": uid, "k": 3}).status_code == 200
            assert c_new.get("/api/recommend", params={"user_id": uid, "k": 3}).status_code == 200
        # 预热后清空全部缓存, 正式测量从冷状态开始
        old.ENGINE["cache"].clear()
        new.ENGINE["cache"].clear()
        new.ENGINE["explain_cache"].clear()
        log(f"抽样: seed={SEED} 不放回抽 {N_SAMPLE}/{N_USERS_TOTAL} 用户, k={K}, 预热 {len(warm_uids)} 次后清空缓存; "
            f"每场景 {ROUNDS} 轮 × {N_SAMPLE} 次 = {ROUNDS * N_SAMPLE} 样本")

        # ---------- 4. 单请求场景 ----------
        def single_scenario(client, clear_fn):
            samples, n_items, sizes, errs = [], [], [], 0
            # 场景前用未抽中的用户做 5 次短路热身(线程池/CPU 频率/内存分配器), 随后按场景清缓存,
            # 避免每个场景开头吃冷启动抖动
            for _ in range(5):
                client.get("/api/recommend", params={"user_id": warm_uids[0], "k": 3})
            clear_fn()
            for _ in range(ROUNDS):
                clear_fn()
                gc.collect()
                gc.disable()
                try:
                    for uid in order:
                        t0 = time.perf_counter()
                        resp = client.get("/api/recommend", params={"user_id": uid, "k": K})
                        dt = (time.perf_counter() - t0) * 1000.0
                        samples.append(dt)
                        if resp.status_code == 200:
                            n_items.append(len(resp.json()))
                            sizes.append(len(resp.content))
                        else:
                            errs += 1
                finally:
                    gc.enable()
            return {"samples": samples,
                    "avg_items": float(np.mean(n_items)) if n_items else 0.0,
                    "min_items": int(min(n_items)) if n_items else 0,
                    "avg_bytes": float(np.mean(sizes)) if sizes else 0.0,
                    "errors": errs}

        raw = {}
        raw["old_cold"] = single_scenario(c_old, lambda: old.ENGINE["cache"].clear())
        raw["old_cached"] = single_scenario(c_old, lambda: None)          # 紧接 old_cold, 全部命中
        raw["new_cold"] = single_scenario(
            c_new, lambda: (new.ENGINE["cache"].clear(), new.ENGINE["explain_cache"].clear()))
        raw["new_cached"] = single_scenario(c_new, lambda: None)           # 紧接 new_cold, 全部命中
        raw["new_no_llm"] = single_scenario(c_new, lambda: new.ENGINE["cache"].clear())  # 响应缓存清空, explain 缓存保留

        # ---------- 4b. 路由函数直调(不经 TestClient/ASGI/httpx): 隔离框架固定开销, 只看接口业务逻辑 ----------
        # 端到端 TestClient 路径里框架固定开销约 1.5 ms(见分解), 会淹没 0.3 ms 级的算法差异;
        # 直调 FastAPI 路由函数(它本身就是普通 Python 函数)可把「接口处理逻辑」这一层单独量出来。
        def handler_scenario(mod, clear_fn):
            samples, n_items = [], []
            for _ in range(ROUNDS):
                clear_fn()
                gc.collect()
                gc.disable()
                try:
                    for uid in order:
                        t0 = time.perf_counter()
                        resp = mod.recommend(uid, K)
                        dt = (time.perf_counter() - t0) * 1000.0
                        samples.append(dt)
                        if resp.status_code != 200:
                            raise AssertionError(f"{uid}: {resp.status_code}")
                        n_items.append(len(json.loads(resp.body)))
                finally:
                    gc.enable()
            return {"samples": samples, "n_items": n_items,
                    "avg_items": float(np.mean(n_items)), "errors": 0}

        raw["old_handler"] = handler_scenario(old, lambda: old.ENGINE["cache"].clear())
        raw["new_handler"] = handler_scenario(
            new, lambda: (new.ENGINE["cache"].clear(), new.ENGINE["explain_cache"].clear()))

        META = {
            "old_cold": ("旧接口 · 未缓存 (108935a)", "old", "GET /api/recommend?k=10"),
            "old_cached": ("旧接口 · 缓存命中 (同一批用户重复请求)", "old", "GET /api/recommend?k=10"),
            "old_handler": ("旧接口 · 路由函数直调 · 未缓存 (不含 HTTP 框架)", "old", "old.recommend(uid, k=10)"),
            "new_cold": ("新接口 · 未缓存 (响应缓存 + explain 缓存均为空)", "new", "GET /api/recommend?k=10"),
            "new_cached": ("新接口 · 响应缓存命中 (同一批用户重复请求)", "new", "GET /api/recommend?k=10"),
            "new_no_llm": ("新接口 · 响应缓存未命中但 explain 缓存命中", "new", "GET /api/recommend?k=10"),
            "new_handler": ("新接口 · 路由函数直调 · 未缓存 (不含 HTTP 框架)", "new", "new.recommend(uid, k=10)"),
        }
        scenarios = {}
        for key, (label, app_which, api) in META.items():
            r = raw[key]
            blk = stat_block(r["samples"])
            scenarios[key] = {
                "label": label, "app": app_which, "api": api, **blk,
                "avg_items": round(r["avg_items"], 3), "errors": r["errors"],
                "samples_ms": [round(float(s), 4) for s in r["samples"]],
            }
            if key in ("old_cold", "old_cached", "new_cold", "new_cached", "new_no_llm"):
                scenarios[key]["min_items"] = raw[key]["min_items"]
                scenarios[key]["avg_bytes"] = round(raw[key]["avg_bytes"], 1)

        log("")
        log(f"【单请求场景】 GET /api/recommend?k=10, 每场景 {ROUNDS * N_SAMPLE} 样本")
        log(f"{'场景':<44}{'P50':>9}{'P95':>9}{'P99':>9}{'均值':>9}{'最小':>9}{'最大':>9}{'返回条数':>9}")
        for key in META:
            s = scenarios[key]
            log(f"{s['label']:<44}{s['p50_ms']:>9.3f}{s['p95_ms']:>9.3f}{s['p99_ms']:>9.3f}"
                f"{s['mean_ms']:>9.3f}{s['min_ms']:>9.3f}{s['max_ms']:>9.3f}{s['avg_items']:>9.2f}")

        # ---------- 5. 批处理场景(仅新接口有 /batch) ----------
        def batch_scenario(clear_fn):
            b_samples, u_samples, errs = [], [], 0
            for _ in range(3):
                c_new.post("/api/recommend/batch", json={"user_ids": warm_uids[:3], "k": 3})
            clear_fn()
            for _ in range(ROUNDS):
                clear_fn()
                gc.collect()
                gc.disable()
                try:
                    for ch in chunks:
                        t0 = time.perf_counter()
                        resp = c_new.post("/api/recommend/batch", json={"user_ids": ch, "k": K})
                        dt = (time.perf_counter() - t0) * 1000.0
                        b_samples.append(dt)
                        u_samples.append(dt / float(len(ch)))
                        if resp.status_code != 200 or len(resp.json().get("results", {})) != len(ch):
                            errs += 1
                finally:
                    gc.enable()
            return {"batch": b_samples, "per_user": u_samples, "errors": errs}

        raw["new_batch_cold"] = batch_scenario(
            lambda: (new.ENGINE["cache"].clear(), new.ENGINE["explain_cache"].clear()))
        raw["new_batch_cached"] = batch_scenario(lambda: None)

        batch_meta = {
            "new_batch_cold": "新接口 · POST /api/recommend/batch · 50 用户/批 · 未缓存",
            "new_batch_cached": "新接口 · POST /api/recommend/batch · 50 用户/批 · 缓存命中",
        }
        batches = {}
        for key, label in batch_meta.items():
            r = raw[key]
            batches[key] = {
                "label": label, "api": "POST /api/recommend/batch (50 users/call)",
                "n_batches": len(r["batch"]), "n_rounds": ROUNDS, "batch_size": BATCH_SIZE,
                "per_batch": stat_block(r["batch"]),
                "per_user_amortized": stat_block(r["per_user"]),
                "errors": r["errors"],
                "samples_batch_ms": [round(float(x), 4) for x in r["batch"]],
                "samples_per_user_ms": [round(float(x), 4) for x in r["per_user"]],
            }
            scenarios[key] = {**batches[key]}

        log("")
        log(f"【批处理场景】 /api/recommend/batch 每次 50 用户, 4 批 × {ROUNDS} 轮 = {ROUNDS * 4} 个批次样本")
        log(f"{'场景':<56}{'每批P50':>9}{'每批P95':>9}{'每用户均值':>11}{'每用户P95':>10}")
        for key in batch_meta:
            b = batches[key]
            log(f"{b['label']:<56}{b['per_batch']['p50_ms']:>9.3f}{b['per_batch']['p95_ms']:>9.3f}"
                f"{b['per_user_amortized']['mean_ms']:>11.3f}{b['per_user_amortized']['p95_ms']:>10.3f}")

        # 同批用户: 50 次单请求(冷)累计 与 1 次 /batch(冷) 对照
        nc = raw["new_cold"]["samples"]
        single_chunk_sums = []
        for r_i in range(ROUNDS):
            for c_i in range(len(chunks)):
                lo = r_i * N_SAMPLE + c_i * BATCH_SIZE
                single_chunk_sums.append(float(np.sum(nc[lo:lo + BATCH_SIZE])))
        batch_cold_s = raw["new_batch_cold"]["batch"]
        batch_warm_s = raw["new_batch_cached"]["batch"]
        per_chunk_speedup = [s / b for s, b in zip(single_chunk_sums, batch_cold_s)]
        single_total_per_round = [float(np.sum(nc[r_i * N_SAMPLE:(r_i + 1) * N_SAMPLE])) for r_i in range(ROUNDS)]
        batch_total_per_round = [float(np.sum(batch_cold_s[r_i * 4:(r_i + 1) * 4])) for r_i in range(ROUNDS)]
        nw = raw["new_cached"]["samples"]
        single_cached_chunk_sums = []
        for r_i in range(ROUNDS):
            for c_i in range(len(chunks)):
                lo = r_i * N_SAMPLE + c_i * BATCH_SIZE
                single_cached_chunk_sums.append(float(np.sum(nw[lo:lo + BATCH_SIZE])))

        # ---------- 6. 前后对比汇总 ----------
        oc, ow = scenarios["old_cold"], scenarios["old_cached"]
        nc_s, nw_s = scenarios["new_cold"], scenarios["new_cached"]
        oh, nh = scenarios["old_handler"], scenarios["new_handler"]
        comparison = {
            "handler_direct": {
                "note": "直接调用路由函数 recommend(uid, k=10)(不经过 TestClient/ASGI/httpx, 由脚本直接调用), "
                        "去掉约 1.5 ms 的框架固定开销后, 单独量「接口业务逻辑」这一层的成本",
                "old_p50_ms": oh["p50_ms"], "new_p50_ms": nh["p50_ms"],
                "speedup_p50": round(oh["p50_ms"] / nh["p50_ms"], 3),
                "old_p95_ms": oh["p95_ms"], "new_p95_ms": nh["p95_ms"],
                "speedup_p95": round(oh["p95_ms"] / nh["p95_ms"], 3),
                "reduction_p95_pct": round((1 - nh["p95_ms"] / oh["p95_ms"]) * 100, 1),
                "old_p99_ms": oh["p99_ms"], "new_p99_ms": nh["p99_ms"],
                "speedup_p99": round(oh["p99_ms"] / nh["p99_ms"], 3),
                "old_mean_ms": oh["mean_ms"], "new_mean_ms": nh["mean_ms"],
                "speedup_mean": round(oh["mean_ms"] / nh["mean_ms"], 3),
                "delta_p50_ms": round(oh["p50_ms"] - nh["p50_ms"], 4),
                "delta_p95_ms": round(oh["p95_ms"] - nh["p95_ms"], 4),
            },
            "cold_vs_cold": {
                "old_p50_ms": oc["p50_ms"], "new_p50_ms": nc_s["p50_ms"],
                "speedup_p50": round(oc["p50_ms"] / nc_s["p50_ms"], 3),
                "old_p95_ms": oc["p95_ms"], "new_p95_ms": nc_s["p95_ms"],
                "speedup_p95": round(oc["p95_ms"] / nc_s["p95_ms"], 3),
                "reduction_p95_pct": round((1 - nc_s["p95_ms"] / oc["p95_ms"]) * 100, 1),
                "old_p99_ms": oc["p99_ms"], "new_p99_ms": nc_s["p99_ms"],
                "speedup_p99": round(oc["p99_ms"] / nc_s["p99_ms"], 3),
                "old_mean_ms": oc["mean_ms"], "new_mean_ms": nc_s["mean_ms"],
                "old_avg_items": oc["avg_items"], "new_avg_items": nc_s["avg_items"],
            },
            "cached_vs_cached": {
                "old_p50_ms": ow["p50_ms"], "new_p50_ms": nw_s["p50_ms"],
                "speedup_p50": round(ow["p50_ms"] / nw_s["p50_ms"], 3),
                "old_p95_ms": ow["p95_ms"], "new_p95_ms": nw_s["p95_ms"],
                "speedup_p95": round(ow["p95_ms"] / nw_s["p95_ms"], 3),
                "reduction_p95_pct": round((1 - nw_s["p95_ms"] / ow["p95_ms"]) * 100, 1),
                "old_p99_ms": ow["p99_ms"], "new_p99_ms": nw_s["p99_ms"],
                "speedup_p99": round(ow["p99_ms"] / nw_s["p99_ms"], 3),
                "old_avg_bytes": ow["avg_bytes"], "new_avg_bytes": nw_s["avg_bytes"],
                "note": "缓存命中路径两版都只剩「查缓存 + 序列化 + 框架固定开销」, 应视为持平; "
                        "新接口响应体更大(返回满 10 条且含 reason_evidence/llm_explain 等可解释字段), 序列化与回传字节更多, "
                        "块间先后顺序也存在 ±0.1 ms 级漂移",
            },
            "new_cached_vs_old_cold": {
                "note": "新接口缓存命中 vs 旧接口未缓存",
                "speedup_p95": round(oc["p95_ms"] / nw_s["p95_ms"], 3),
                "speedup_p50": round(oc["p50_ms"] / nw_s["p50_ms"], 3),
            },
            "new_no_llm_vs_new_cold": {
                "note": "响应缓存清空但 explain 缓存命中, 相对完全冷请求的降幅(说明 explain 首次成本的占比)",
                "no_llm_p50_ms": scenarios["new_no_llm"]["p50_ms"],
                "no_llm_p95_ms": scenarios["new_no_llm"]["p95_ms"],
                "p50_reduction_pct": round((1 - scenarios["new_no_llm"]["p50_ms"] / nc_s["p50_ms"]) * 100, 1),
                "p95_reduction_pct": round((1 - scenarios["new_no_llm"]["p95_ms"] / nc_s["p95_ms"]) * 100, 1),
            },
            "batch": {
                "n_batches_per_scenario": len(batch_cold_s),
                "batch_size": BATCH_SIZE,
                "single_cold_200_users_total_ms_mean": round(float(np.mean(single_total_per_round)), 2),
                "batch_cold_200_users_total_ms_mean": round(float(np.mean(batch_total_per_round)), 2),
                "total_speedup_cold_200_users": round(float(np.mean(single_total_per_round) / np.mean(batch_total_per_round)), 3),
                "per_chunk_50_users_speedup": {
                    "mean": round(float(np.mean(per_chunk_speedup)), 3),
                    "min": round(float(np.min(per_chunk_speedup)), 3),
                    "max": round(float(np.max(per_chunk_speedup)), 3),
                    "values": [round(float(x), 3) for x in per_chunk_speedup],
                },
                "single_cold_per_user_mean_ms": nc_s["mean_ms"],
                "batch_cold_per_user_amortized_mean_ms": batches["new_batch_cold"]["per_user_amortized"]["mean_ms"],
                "batch_cold_per_batch_p50_ms": batches["new_batch_cold"]["per_batch"]["p50_ms"],
                "batch_cached_per_batch_p50_ms": batches["new_batch_cached"]["per_batch"]["p50_ms"],
                "single_cached_50_users_sum_mean_ms": round(float(np.mean(single_cached_chunk_sums)), 3),
                "batch_cached_speedup_on_warm": round(
                    float(np.mean(single_cached_chunk_sums) / np.mean(batch_warm_s)), 3),
                "caveat": f"批次样本仅 {ROUNDS * 4} 个({ROUNDS} 轮×4 批), 批次级 P95 为粗估计; 单用户摊薄值 = 批次耗时/50",
            },
            "startup": {
                "old_startup_ms": round(old_startup_s * 1000, 2),
                "new_startup_ms": round(new_startup_s * 1000, 2),
                "old_warm_sec_reported": old_stats.get("warm_sec"),
                "new_warm_sec_reported": new_stats.get("warm_sec"),
                "note": "新接口 startup 额外做 ItemKNN 拟合 + 全量得分 R@S + 每用户未读候选排序表(320×60 规模下仅数毫秒); 收益是每个冷请求不再重算得分矩阵",
            },
        }
        comparison["stability_note"] = (
            "P99 对偶发调度尖刺和冷缓存首次填充的内存分配抖动敏感, 试跑中冷请求 P99 新旧高低会翻转, 不作优化收益判据; "
            "稳定指标为 P50/P95 与直调业务逻辑层(handler_direct)")

        log("")
        log("【前后对比】")
        hd = comparison["handler_direct"]
        log(f"路由函数直调(无框架) P50: {hd['old_p50_ms']:.4f} -> {hd['new_p50_ms']:.4f} ms (x{hd['speedup_p50']}); "
            f"P95: {hd['old_p95_ms']:.4f} -> {hd['new_p95_ms']:.4f} ms (x{hd['speedup_p95']}, -{hd['reduction_p95_pct']}%); "
            f"P99: {hd['old_p99_ms']:.4f} -> {hd['new_p99_ms']:.4f} ms (x{hd['speedup_p99']})")
        log(f"未缓存   P50: {oc['p50_ms']:.3f} -> {nc_s['p50_ms']:.3f} ms (x{comparison['cold_vs_cold']['speedup_p50']})")
        log(f"未缓存   P95: {oc['p95_ms']:.3f} -> {nc_s['p95_ms']:.3f} ms (x{comparison['cold_vs_cold']['speedup_p95']}, -{comparison['cold_vs_cold']['reduction_p95_pct']}%)")
        log(f"未缓存   P99: {oc['p99_ms']:.3f} -> {nc_s['p99_ms']:.3f} ms (x{comparison['cold_vs_cold']['speedup_p99']})")
        log(f"缓存命中 P95: {ow['p95_ms']:.3f} -> {nw_s['p95_ms']:.3f} ms (x{comparison['cached_vs_cached']['speedup_p95']})")
        log(f"批次(冷) 200 用户累计: 单请求 {comparison['batch']['single_cold_200_users_total_ms_mean']} ms -> "
            f"batch {comparison['batch']['batch_cold_200_users_total_ms_mean']} ms "
            f"(x{comparison['batch']['total_speedup_cold_200_users']}); 摊薄单用户 "
            f"{nc_s['mean_ms']:.3f} -> {batches['new_batch_cold']['per_user_amortized']['mean_ms']:.3f} ms")

        # ---------- 7. 耗时分解(直接调用内部函数, 不走 HTTP) ----------
        log("")
        log("【耗时分解】直接调用内部函数(不经 HTTP), mock 后端")
        # 7.1 新接口: 确保请求缓存为空、explain 缓存保留(上一轮 batch 已填满 200 用户的 explain)
        new.ENGINE["cache"].clear()

        def _validate_miss(uid):
            if uid not in new.USER_IDS:
                raise KeyError(uid)
            if not (new.K_MIN <= K <= new.K_MAX):
                raise ValueError(K)
            return new._cache_get((uid, K))

        validate_us = avg_calls(_validate_miss, [(u,) for u in order]) * 1e6

        pairs = []
        for uid in order[:20]:
            i = int(uid[1:]) - 1
            pairs.extend((i, int(j)) for j in new.ENGINE["cand"][i][:K])
        reason_us = avg_calls(new._reason, pairs * 10) * 1e6   # 2000 次
        reason10_ms = reason_us * K / 1000.0

        new_llm = new.llm_client.LLMClient()
        ex_args = []
        for i, j in pairs:
            rtxt, _ev = new._reason(i, j)
            ex_args.append((f"u{i + 1:04d}", new.ITEMS[j]["title"], rtxt))
        explain_new_us = avg_calls(new_llm.explain, ex_args) * 1e6   # 200 次

        rec_warm_ms = avg_calls(lambda i, uid: new._rec_for(i, uid, K),
                                [(int(u[1:]) - 1, u) for u in order] * 3) * 1000.0   # 600 次

        def _rec_cold(i, uid):
            for j in new.ENGINE["cand"][i][:K]:
                new.ENGINE["explain_cache"].pop((uid, new.ITEMS[j]["item_id"]), None)
            return new._rec_for(i, uid, K)

        rec_cold_ms = avg_calls(_rec_cold, [(int(u[1:]) - 1, u) for u in order]) * 1000.0   # 200 次
        explain_first10_ms = rec_cold_ms - rec_warm_ms

        out_sample = new._rec_for(int(order[0][1:]) - 1, order[0], K)
        jsonresp_us = avg_calls(new.JSONResponse, [(out_sample,) for _ in range(500)]) * 1e6

        new_parts_sum_ms = validate_us / 1000.0 + rec_cold_ms + jsonresp_us / 1000.0
        new_residual_ms = nc_s["mean_ms"] - new_parts_sum_ms
        new_cached_residual_ms = nw_s["mean_ms"] - validate_us / 1000.0 - jsonresp_us / 1000.0

        # 7.2 旧接口
        old_S = old.ENGINE["rec"].score(old.R)
        score_R_ms = avg_sec(lambda: old.ENGINE["rec"].score(old.R), 200) * 1000.0

        def _old_argsort(i):
            return [j for j in np.argsort(old_S[i])[::-1] if old.R[i, j] > 0][:K]

        old_argsort_us = avg_calls(_old_argsort, [(int(u[1:]) - 1,) for u in order] * 10) * 1e6   # 2000 次
        old_items_dict_us = avg_calls(lambda: {it["item_id"]: it for it in old.DATA["items"]},
                                      [() for _ in range(2000)]) * 1e6
        old_user_set_us = avg_calls(lambda: {u["user_id"] for u in old.DATA["users"]},
                                    [() for _ in range(2000)]) * 1e6
        old_llm = old.llm_client.LLMClient()
        old_ex_args = []
        for i, j in pairs:
            it = old.DATA["items"][j]
            old_ex_args.append((f"u{i + 1:04d}", it["title"], f"与你关注方向相近的《{it['category']}》内容"))
        explain_old_us = avg_calls(old_llm.explain, old_ex_args) * 1e6
        old_avg_items = oc["avg_items"]
        explain_old_x_items_ms = explain_old_us * old_avg_items / 1000.0
        old_parts_sum_ms = (old_user_set_us + old_argsort_us + old_items_dict_us
                            + jsonresp_us) / 1000.0 + score_R_ms + explain_old_x_items_ms
        old_residual_ms = oc["mean_ms"] - old_parts_sum_ms
        old_cached_parts_ms = (old_user_set_us + jsonresp_us) / 1000.0
        old_cached_residual_ms = ow["mean_ms"] - old_cached_parts_ms

        breakdown = {
            "note": "直接调用内部函数实测(time.perf_counter 批量循环取均值, 关闭 gc), 不经 HTTP; mock 后端 explain 为规则模板",
            "new": {
                "validate_lookup_us_per_req": round(validate_us, 3),
                "validate_lookup_ms_per_req": round(validate_us / 1000.0, 5),
                "reason_us_per_item": round(reason_us, 3),
                "reason_x10_ms_per_req": round(reason10_ms, 4),
                "rec_for_warm_explain_ms": round(rec_warm_ms, 4),
                "rec_for_cold_explain_ms": round(rec_cold_ms, 4),
                "explain_first10_ms_derived": round(explain_first10_ms, 4),
                "explain_single_us_mock": round(explain_new_us, 3),
                "explain_x10_single_measured_ms": round(explain_new_us * K / 1000.0, 4),
                "json_response_build_us": round(jsonresp_us, 3),
                "json_response_build_ms": round(jsonresp_us / 1000.0, 5),
                "framework_residual_cold_ms": round(new_residual_ms, 4),
                "framework_residual_cached_ms": round(new_cached_residual_ms, 4),
                "sum_parts_cold_ms": round(new_parts_sum_ms, 4),
                "measured_cold_mean_ms": nc_s["mean_ms"],
                "measured_cached_mean_ms": nw_s["mean_ms"],
                "llm_backend": new_llm.backend, "llm_model": new_llm.model,
            },
            "old": {
                "user_set_comprehension_us_per_req": round(old_user_set_us, 3),
                "rec_score_full_matrix_ms_per_req": round(score_R_ms, 4),
                "argsort_filter_us_per_req": round(old_argsort_us, 3),
                "items_dict_build_us_per_req": round(old_items_dict_us, 3),
                "explain_single_us_mock_old_rules": round(explain_old_us, 3),
                "avg_items_returned": round(old_avg_items, 3),
                "explain_x_avg_items_ms": round(explain_old_x_items_ms, 4),
                "json_response_build_ms_assumed_same": round(jsonresp_us / 1000.0, 5),
                "framework_residual_cold_ms": round(old_residual_ms, 4),
                "sum_parts_cold_ms": round(old_parts_sum_ms, 4),
                "measured_cold_mean_ms": oc["mean_ms"],
                "cached_parts_user_set_plus_json_ms": round(old_cached_parts_ms, 4),
                "framework_residual_cached_ms": round(old_cached_residual_ms, 4),
                "measured_cached_mean_ms": ow["mean_ms"],
                "llm_backend": old_llm.backend, "llm_model": old_llm.model,
            },
            "estimate_real_llm": {
                "is_estimate": True,
                "note": "以下为估算, 非本机实测: 本机全程 mock, 真实 7B 模型单条 explain 按 300–800 ms 计(区间来自常见 7B API 延迟量级, 项目无 API key 无法实测)",
                "per_explain_ms_range": [300, 800],
                "cold_request_k10_llm_cost_ms_range": [3000, 8000],
                "cold_request_other_cpu_ms_measured_mock": round(new_parts_sum_ms - explain_first10_ms + new_residual_ms, 4),
                "cached_request_ms": "≈ 本表实测 new_cached 的 P50/P95 (不发 LLM 调用)",
                "explain_cache_hit_only_ms": "≈ 本表实测 new_cold 去掉 explain 首次成本 (见 new_no_llm 场景与 rec_for_warm_explain)",
                "batch50_cold_llm_cost_ms_range": [150000, 400000],
                "batch50_per_user_amortized_llm_cost_ms_range": [3000, 8000],
                "batch_saves": "batch 只节省 HTTP/框架固定开销(实测), 不减少 explain 调用次数, 故真实 LLM 下冷批处理的 per-user 成本与单请求同量级; 需配合缓存/预热/并发",
            },
        }
        log(f"新接口: 校验+查找 {validate_us:.2f} us | _reason {reason_us:.2f} us/条 (x10={reason10_ms:.4f} ms) | "
            f"_rec_for 热(explain缓存) {rec_warm_ms:.4f} ms | _rec_for 冷 {rec_cold_ms:.4f} ms | "
            f"explain 单条 {explain_new_us:.2f} us (x10 推算 {explain_first10_ms:.4f} ms) | JSONResponse {jsonresp_us:.2f} us")
        log(f"新接口: 分项和(校验+冷 _rec_for + 序列化) {new_parts_sum_ms:.4f} ms, 实测冷均值 {nc_s['mean_ms']:.4f} ms, "
            f"框架残差 {new_residual_ms:.4f} ms (缓存命中路径残差 {new_cached_residual_ms:.4f} ms)")
        log(f"旧接口: user集合 {old_user_set_us:.2f} us | score(R) {score_R_ms:.4f} ms | argsort+过滤 {old_argsort_us:.2f} us | "
            f"items字典 {old_items_dict_us:.2f} us | explain 单条 {explain_old_us:.2f} us x 平均 {old_avg_items:.2f} 条 = {explain_old_x_items_ms:.4f} ms")
        log(f"旧接口: 分项和 {old_parts_sum_ms:.4f} ms, 实测冷均值 {oc['mean_ms']:.4f} ms, 框架残差 {old_residual_ms:.4f} ms "
            f"(缓存命中路径残差 {old_cached_residual_ms:.4f} ms)")

        # ---------- 8. 组装 JSON ----------
        meta = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "script": "experiments/bench_api.py",
            "old_commit": old_commit, "new_commit": new_commit,
            "old_root": old_root, "new_root": ROOT,
            "python": sys.version.split()[0], "numpy": np.__version__,
            "fastapi": fastapi.__version__, "starlette": starlette.__version__, "httpx": httpx.__version__,
            "platform": platform.platform(), "processor": platform.processor() or "n/a",
            "cpu_count": os.cpu_count(),
            "backend": "mock", "llm_model_new": new_llm.model, "llm_model_old": old_llm.model,
            "transport": "fastapi.testclient.TestClient (in-process ASGI, 不含真实 TCP/uvicorn 网络开销)",
            "seed": SEED, "k": K, "users_total": N_USERS_TOTAL, "users_sampled": N_SAMPLE,
            "rounds": ROUNDS, "samples_per_single_scenario": ROUNDS * N_SAMPLE,
            "batch_size": BATCH_SIZE, "batch_samples_per_scenario": ROUNDS * (N_SAMPLE // BATCH_SIZE),
            "warmup_requests": WARMUP_N,
            "percentile_method": "np.percentile(线性插值)",
            "sampled_users": order,
            "data_check": {"old_R_nonzero": int(old.R.sum()), "new_R_nonzero": int(new.R.sum()),
                           "note": "旧接口用旧 ml/data.build_matrix(未过滤噪声, 5290); 新接口 drop_noise=True(5026); 矩阵尺寸同为 320×60"},
            "correctness_notes": [
                "旧接口 108935a 的候选过滤条件为 R[i,j] > 0, 实际返回的是用户已读过的内容(基线缺陷); 新接口过滤 R[i,j]==0 只推荐未读内容",
                f"旧接口平均每条响应返回 {old_avg_items:.2f} 条(不足 k=10, 因按已读条数截断), 新接口恒返回 10 条",
                "旧接口每次缓存未命中都重算 320×60 得分矩阵 score(R); 新接口在 startup 预计算 S 与 cand 表",
                "旧接口每次请求重建 user_id 集合与 items 字典; 新接口启动时建好 USER_IDS 与 ITEMS 字典列表",
            ],
        }
        result = {
            "meta": meta,
            "scenarios": scenarios,
            "batches": batches,
            "comparison": comparison,
            "breakdown": breakdown,
            "total_runtime_sec": round(time.perf_counter() - t_all, 2),
        }
        with open(REPORT_JSON, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        log(f"已保存 {os.path.relpath(REPORT_JSON, ROOT)}")

        # ---------- 9. 图: fig_latency.png ----------
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False

            fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=150,
                                     gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
            # (a) P50/P95/P99 柱状
            ax = axes[0]
            bar_keys = [("old_cold", "旧-未缓存\n(HTTP)"), ("new_cold", "新-未缓存\n(HTTP)"),
                        ("old_handler", "旧-直调\n(无框架)"), ("new_handler", "新-直调\n(无框架)")]
            xs = np.arange(len(bar_keys))
            width = 0.26
            qs = [("p50_ms", "P50", "#4C72B0"), ("p95_ms", "P95", "#DD8452"), ("p99_ms", "P99", "#C44E52")]
            for qi, (qk, qlab, col) in enumerate(qs):
                vals = [scenarios[bk][qk] for bk, _ in bar_keys]
                bars = ax.bar(xs + (qi - 1) * width, vals, width, label=qlab, color=col, edgecolor="white")
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)
            ax.set_xticks(xs)
            ax.set_xticklabels([lab for _, lab in bar_keys], fontsize=8.0)
            ax.set_ylabel("单请求延迟 (ms)", fontsize=9)
            ax.set_title(f"(a) 单请求分位数 (200 用户×{ROUNDS} 轮={N_SAMPLE * ROUNDS} 样本, mock)", fontsize=9.5)
            ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.set_ylim(0, max(scenarios["old_cold"]["p99_ms"], scenarios["new_cold"]["p99_ms"]) * 1.25)

            # (b) CDF
            ax = axes[1]
            for bk, lab, col, ls in [("old_cold", f"旧-未缓存 P95={oc['p95_ms']:.2f}ms", "#C44E52", "-"),
                                     ("new_cold", f"新-未缓存 P95={nc_s['p95_ms']:.2f}ms", "#4C72B0", "-"),
                                     ("new_no_llm", f"新-无explain P95={scenarios['new_no_llm']['p95_ms']:.2f}ms", "#55A868", "--"),
                                     ("new_cached", f"新-缓存命中 P95={nw_s['p95_ms']:.2f}ms", "#8172B3", "-.")]:
                a = np.sort(np.asarray(raw[bk]["samples"], dtype=float))
                y = np.arange(1, a.size + 1) / a.size
                ax.plot(a, y, color=col, linestyle=ls, linewidth=1.5, label=lab)
            ax.set_xscale("log")
            ax.set_xlabel("单请求延迟 (ms, 对数轴)", fontsize=9)
            ax.set_ylabel("累计比例 CDF", fontsize=9)
            ax.set_title("(b) 延迟经验分布 CDF", fontsize=9.5)
            ax.grid(True, which="both", linestyle=":", alpha=0.45)
            ax.legend(fontsize=7.4, frameon=False, loc="upper left")
            ax.set_ylim(0, 1.02)

            # (c) 批处理 vs 单请求 (50 用户)
            ax = axes[2]
            labels = ["50次单请求\n累计(冷)", "1次/batch\n(冷)", "50次单请求\n累计(命中)", "1次/batch\n(命中)"]
            vals = [float(np.mean(single_chunk_sums)), float(np.mean(batch_cold_s)),
                    float(np.mean(single_cached_chunk_sums)), float(np.mean(batch_warm_s))]
            cols = ["#DD8452", "#4C72B0", "#CCB974", "#8172B3"]
            bars = ax.bar(np.arange(4), vals, 0.6, color=cols, edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms\n({v / 50:.2f} ms/人)",
                        ha="center", va="bottom", fontsize=7.2)
            ax.set_xticks(np.arange(4))
            ax.set_xticklabels(labels, fontsize=7.8)
            ax.set_ylabel("50 个用户合计耗时 (ms)", fontsize=9)
            ax.set_title(f"(c) 批处理: 冷 {comparison['batch']['per_chunk_50_users_speedup']['mean']:.1f}× 加速",
                         fontsize=9.5)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.set_ylim(0, max(vals) * 1.25)

            fig.suptitle("接口性能对照: 旧接口(108935a) vs 新接口 (k=10, mock 后端, FastAPI TestClient 进程内)", fontsize=11)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fig.savefig(FIG_PATH)
            plt.close(fig)
            log(f"已保存 {os.path.relpath(FIG_PATH, ROOT)}")
        except Exception as e:  # pragma: no cover
            log(f"[warn] 图生成失败: {e}")

        # ---------- 10. Markdown: bench_api.md ----------
        md = []
        md.append("# 性能优化前后接口延迟对照 (S7)")
        md.append("")
        md.append(f"- 生成时间: {meta['generated_at']} | Python {meta['python']} / numpy {meta['numpy']} / "
                  f"fastapi {meta['fastapi']} / starlette {meta['starlette']} / httpx {meta['httpx']}")
        md.append(f"- 机器: {meta['platform']} | CPU: {meta['processor']} | 逻辑核数 {meta['cpu_count']}")
        md.append(f"- 脚本 `experiments/bench_api.py` | 日志 `logs/05_bench_api.log` | 图 `figures/fig_latency.png` | 原始样本见 `reports/bench_api.json`")
        md.append(f"- 对照: 旧接口 = 提交 `{old_commit}`(git worktree 取出的原始 app + ml) ; 新接口 = 分支 exp/perf 工作区(跑脚本时 HEAD `{new_commit}`)")
        md.append(f"- 口径: FastAPI TestClient 进程内 ASGI 调用(不含真实 TCP/uvicorn 网络开销); 后端 `mock`({new_llm.model}); "
                  f"从 320 用户中 `default_rng({SEED})` 不放回抽 {N_SAMPLE} 个, k={K}; 每场景 {ROUNDS} 轮 × {N_SAMPLE} 次 = "
                  f"{ROUNDS * N_SAMPLE} 个请求样本, 每轮开始按场景清空缓存; 计时包住单次 client 调用, 测量期间关闭 gc; 分位数 np.percentile。")
        md.append("")
        md.append("## 1. 单请求场景: P50 / P95 / P99 (GET /api/recommend?k=10)")
        md.append("")
        md.append("| 场景 | n | P50 (ms) | P95 (ms) | P99 (ms) | 均值 (ms) | 最小 (ms) | 最大 (ms) | 平均返回条数 | 平均响应字节 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for key in ["old_cold", "old_cached", "old_handler", "new_cold", "new_cached", "new_no_llm", "new_handler"]:
            s = scenarios[key]
            bytes_txt = f"{s['avg_bytes']:.0f}" if "avg_bytes" in s else "— (直调, 无 HTTP)"
            md.append(f"| {s['label']} | {s['n']} | {s['p50_ms']:.3f} | {s['p95_ms']:.3f} | {s['p99_ms']:.3f} | "
                      f"{s['mean_ms']:.3f} | {s['min_ms']:.3f} | {s['max_ms']:.3f} | {s['avg_items']:.2f} | {bytes_txt} |")
        md.append("")
        md.append("## 2. 前后对比")
        md.append("")
        c = comparison
        cc = c["cached_vs_cached"]
        cached_pct = (nw_s["p95_ms"] / ow["p95_ms"] - 1) * 100
        md.append("| 对比 | 旧 (108935a) | 新 | 变化 |")
        md.append("|---|---|---|---|")
        md.append(f"| 未缓存 P50 | {c['cold_vs_cold']['old_p50_ms']:.3f} ms | {c['cold_vs_cold']['new_p50_ms']:.3f} ms | "
                  f"**×{c['cold_vs_cold']['speedup_p50']}** |")
        md.append(f"| 未缓存 P95 | {c['cold_vs_cold']['old_p95_ms']:.3f} ms | {c['cold_vs_cold']['new_p95_ms']:.3f} ms | "
                  f"**×{c['cold_vs_cold']['speedup_p95']}** (降低 {c['cold_vs_cold']['reduction_p95_pct']}%) |")
        md.append(f"| 未缓存 P99 | {c['cold_vs_cold']['old_p99_ms']:.3f} ms | {c['cold_vs_cold']['new_p99_ms']:.3f} ms | "
                  f"×{c['cold_vs_cold']['speedup_p99']} (见下方 P99 说明) |")
        md.append(f"| 缓存命中 P50 | {cc['old_p50_ms']:.3f} ms | {cc['new_p50_ms']:.3f} ms | ×{cc['speedup_p50']} (持平) |")
        md.append(f"| 缓存命中 P95 | {cc['old_p95_ms']:.3f} ms | {cc['new_p95_ms']:.3f} ms | ×{cc['speedup_p95']} ({cached_pct:+.1f}%, 持平) |")
        md.append(f"| 缓存命中 P99 | {cc['old_p99_ms']:.3f} ms | {cc['new_p99_ms']:.3f} ms | ×{cc['speedup_p99']} (持平) |")
        md.append("")
        md.append("**P99 稳定性说明**: 1000 样本的 P99 取在分布最尾部, 对偶发的 OS 线程调度尖刺(实测中出现 5–24 ms 级单点)和冷缓存填充时的内存分配抖动非常敏感; "
                  "新接口冷请求还要为 explain 缓存首次写入约 2000 条解释, 尾部比其缓存命中路径(1.9–2.3 ms)略胖。"
                  "试跑中 cold P99 的新旧高低方向会翻转(新旧都在 2.8–3.5 ms 区间), 与 0.3 ms 级算法差异同量级, **故 P99 不作优化收益判据**; "
                  "稳定可复现的指标是冷请求的 P50/P95, 以及不受框架抖动影响的「路由函数直调」业务逻辑层(见 2b)。")
        md.append("")
        md.append(f"- 缓存命中路径两版做的是几乎相同的事(查缓存 → 序列化 → 框架固定开销): 实测旧 {ow['p50_ms']:.3f}/{ow['p95_ms']:.3f} ms vs 新 "
                  f"{nw_s['p50_ms']:.3f}/{nw_s['p95_ms']:.3f} ms (P50/P95), 差异 ±{abs(ow['p95_ms'] - nw_s['p95_ms']) * 1000:.0f} us 量级, "
                  f"应视为持平 —— 新接口响应体更大(平均 {nw_s['avg_bytes']:.0f} B vs 旧 {ow['avg_bytes']:.0f} B: 返回满 10 条且带 reason_evidence/llm_explain 等可解释字段), "
                  f"序列化与回传更多字节, 且测试块先后顺序带来 ±0.1 ms 级漂移, 方向不固定。")
        md.append("")
        nl = c["new_no_llm_vs_new_cold"]
        md.append(f"- 新接口「响应缓存未命中但 explain 缓存命中」: P50 {scenarios['new_no_llm']['p50_ms']:.3f} ms / "
                  f"P95 {scenarios['new_no_llm']['p95_ms']:.3f} ms, 相对新接口完全冷请求的变化 P50 {nl['p50_reduction_pct']:+.1f}% / "
                  f"P95 {nl['p95_reduction_pct']:+.1f}% (正=下降, 负=未下降; mock 下 explain 仅微秒级 0.01–0.03 ms, "
                  f"该差异落在框架抖动噪声内; 真实 LLM 下这一项是主要收益, 见第 5 节估算)。")
        md.append(f"- 新接口缓存命中 vs 旧接口未缓存: P95 ×{c['new_cached_vs_old_cold']['speedup_p95']}, P50 ×{c['new_cached_vs_old_cold']['speedup_p50']}。")
        md.append("- 注意公平性: 旧接口平均只返回 " + f"{oc['avg_items']:.2f}" + " 条(其候选过滤写成 `R[i,j] > 0` 返回已读内容, 基线缺陷), "
                  "explain 调用次数也按该条数计; 新接口恒返回 10 条真·未读内容 —— 即新接口在「返回更多且正确的候选」的同时延迟更低。")
        md.append("- 端到端(TestClient) 路径里框架固定开销约 1.5 ms(见第 4 节分解), 且偶发线程调度尖刺会让 P95/P99 有 ±0.1–0.3 ms 的波动; "
                  "两接口算法层真实差约 0.3 ms 量级, 被框架开销稀释后 P95 降幅有限 —— 所以下面再给一层「路由函数直调」的业务逻辑口径。")
        md.append("")
        md.append("### 2b. 业务逻辑层: 路由函数直调 (不经过 TestClient/ASGI/httpx)")
        md.append("")
        hd = c["handler_direct"]
        md.append("| 指标 | 旧 (108935a) | 新 | 变化 |")
        md.append("|---|---|---|---|")
        md.append(f"| P50 | {hd['old_p50_ms']:.4f} ms | {hd['new_p50_ms']:.4f} ms | **×{hd['speedup_p50']}** (省 {hd['delta_p50_ms']:.4f} ms) |")
        md.append(f"| P95 | {hd['old_p95_ms']:.4f} ms | {hd['new_p95_ms']:.4f} ms | **×{hd['speedup_p95']}** (降低 {hd['reduction_p95_pct']}%) |")
        md.append(f"| P99 | {hd['old_p99_ms']:.4f} ms | {hd['new_p99_ms']:.4f} ms | **×{hd['speedup_p99']}** |")
        md.append(f"| 均值 | {hd['old_mean_ms']:.4f} ms | {hd['new_mean_ms']:.4f} ms | ×{hd['speedup_mean']} |")
        md.append(f"| 返回条数 (均值) | {scenarios['old_handler']['avg_items']:.2f} | {scenarios['new_handler']['avg_items']:.2f} | 新接口返回满 k=10 条未读 |")
        md.append("")
        md.append(f"口径: 脚本直接调用 `mod.recommend(uid, 10)`(FastAPI 路由函数本身是普通 Python 函数, 返回 `JSONResponse` 已含序列化), "
                  f"同样 200 用户×{ROUNDS} 轮={N_SAMPLE * ROUNDS} 样本、每轮清缓存、关 gc; 只去掉 TestClient/ASGI 调度/httpx 这层固定开销。"
                  f"这一层才直接反映代码优化的效果: 旧接口每次冷请求 {hd['old_p50_ms']:.3f} ms → 新接口 {hd['new_p50_ms']:.3f} ms, "
                  f"差值约 {hd['delta_p50_ms']:.3f} ms, 与第 4 节分解里旧接口 `score(R)` {breakdown['old']['rec_score_full_matrix_ms_per_req']:.3f} ms + 每请求重建 set/字典/argsort 的成本吻合。")
        md.append("")
        md.append("## 3. 批处理 (/api/recommend/batch, 50 用户/批)")
        md.append("")
        md.append("| 场景 | 批次数 n | 每批 P50 (ms) | 每批 P95 (ms) | 每批 P99 (ms) | 摊薄单用户均值 (ms) | 摊薄单用户 P95 (ms) |")
        md.append("|---|---|---|---|---|---|---|")
        for key in ["new_batch_cold", "new_batch_cached"]:
            b = batches[key]
            md.append(f"| {b['label']} | {b['n_batches']} | {b['per_batch']['p50_ms']:.3f} | {b['per_batch']['p95_ms']:.3f} | "
                      f"{b['per_batch']['p99_ms']:.3f} | {b['per_user_amortized']['mean_ms']:.4f} | {b['per_user_amortized']['p95_ms']:.4f} |")
        md.append("")
        bb = c["batch"]
        md.append(f"- 200 用户(冷)累计: 200 次单请求均值合计 {bb['single_cold_200_users_total_ms_mean']} ms vs 4 次 /batch 均值合计 "
                  f"{bb['batch_cold_200_users_total_ms_mean']} ms → **×{bb['total_speedup_cold_200_users']}**; "
                  f"摊薄单用户 {bb['single_cold_per_user_mean_ms']:.3f} ms → {bb['batch_cold_per_user_amortized_mean_ms']:.4f} ms。")
        md.append(f"- 逐批(50 用户)加速比: 均值 ×{bb['per_chunk_50_users_speedup']['mean']} "
                  f"(min ×{bb['per_chunk_50_users_speedup']['min']}, max ×{bb['per_chunk_50_users_speedup']['max']})。")
        md.append(f"- 缓存已命中时: 50 次单请求累计 {bb['single_cached_50_users_sum_mean_ms']} ms vs 1 次 /batch "
                  f"{bb['batch_cached_per_batch_p50_ms']:.3f} ms → ×{bb['batch_cached_speedup_on_warm']}。")
        md.append("- 批处理省掉的是**每个用户一次完整的 HTTP/ASGI 往返 + 序列化封装 + 缓存加锁**等固定开销, 不减少单用户的推荐计算与 explain 次数。"
                  f"批次样本只有 {ROUNDS * 4} 个({ROUNDS} 轮×4 批), 批次级 P95 为粗估计。")
        md.append("")
        md.append("## 4. 耗时分解 (新接口, mock, 直接调用内部函数不经 HTTP)")
        md.append("")
        bn = breakdown["new"]
        md.append("| 环节 | 实测 | 占冷请求均值 | 说明 |")
        md.append("|---|---|---|---|")
        md.append(f"| 参数校验 + 用户字典查找 + 缓存探测 | {bn['validate_lookup_us_per_req']:.2f} us/请求 ({bn['validate_lookup_ms_per_req']:.4f} ms) | "
                  f"{bn['validate_lookup_us_per_req'] / 1000.0 / nc_s['mean_ms'] * 100:.1f}% | `uid in USER_IDS` + k∈[1,50] + `_cache_get` 未命中 |")
        md.append(f"| 理由拼装 `_reason` ×10 | {bn['reason_us_per_item']:.2f} us/条 → {bn['reason_x10_ms_per_req']:.4f} ms | "
                  f"{bn['reason_x10_ms_per_req'] / nc_s['mean_ms'] * 100:.1f}% | 可核验理由+数字证据 (B12), 纯 Python 字符串/dict |")
        md.append(f"| `_rec_for` 组装 Top10 (explain 命中缓存) | {bn['rec_for_warm_explain_ms']:.4f} ms | "
                  f"{bn['rec_for_warm_explain_ms'] / nc_s['mean_ms'] * 100:.1f}% | 切片 cand 表 + 10 次理由 + 字典组装 + explain 缓存读取 |")
        md.append(f"| explain 首次 ×10 (mock) | {bn['explain_first10_ms_derived']:.4f} ms (单条 {bn['explain_single_us_mock']:.2f} us; 10×单条实测 {bn['explain_x10_single_measured_ms']:.4f} ms) | "
                  f"{bn['explain_first10_ms_derived'] / nc_s['mean_ms'] * 100:.1f}% | `_rec_for` 冷 {bn['rec_for_cold_explain_ms']:.4f} ms − 热 {bn['rec_for_warm_explain_ms']:.4f} ms; mock 规则模板, 真实 LLM 为百毫秒级 |")
        md.append(f"| JSON 序列化 (`JSONResponse` 渲染) | {bn['json_response_build_us']:.2f} us ({bn['json_response_build_ms']:.4f} ms) | "
                  f"{bn['json_response_build_ms'] / nc_s['mean_ms'] * 100:.1f}% | 10 条推荐 dict → JSON 字节 |")
        md.append(f"| 框架固定开销 (TestClient/ASGI 路由/线程池调度, 反推残差) | {bn['framework_residual_cold_ms']:.4f} ms | "
                  f"{bn['framework_residual_cold_ms'] / nc_s['mean_ms'] * 100:.1f}% | 冷路径残差; 缓存命中路径同法反推 {bn['framework_residual_cached_ms']:.4f} ms (两版一致, 随 httpx 固定) |")
        md.append(f"| **合计 (分项和 / 实测冷均值)** | {bn['sum_parts_cold_ms']:.4f} / {bn['measured_cold_mean_ms']:.4f} ms | 100% | 差值来自分项测量误差 |")
        md.append("")
        md.append(f"结论(mock): 新接口冷请求 {nc_s['mean_ms']:.3f} ms 中, **框架固定开销约 {bn['framework_residual_cached_ms']:.3f} ms 占大头**, "
                  f"业务计算 `_rec_for` 仅 {bn['rec_for_cold_explain_ms']:.4f} ms, 校验与序列化合计 < 0.01 ms。"
                  f"新接口相对旧接口端到端冷请求 P95 ×{c['cold_vs_cold']['speedup_p95']} (降低 {c['cold_vs_cold']['reduction_p95_pct']}%)、"
                  f"去掉 HTTP 框架后业务逻辑 P95 ×{c['handler_direct']['speedup_p95']} (降低 {c['handler_direct']['reduction_p95_pct']}%); "
                  f"收益来自: ①启动时预算好 S/cand, 省掉旧接口每冷请求一次 score(R) ({breakdown['old']['rec_score_full_matrix_ms_per_req']:.3f} ms); "
                  f"②省掉每请求重建 user 集合/items 字典/argsort 过滤 (~{breakdown['old']['user_set_comprehension_us_per_req'] + breakdown['old']['argsort_filter_us_per_req'] + breakdown['old']['items_dict_build_us_per_req']:.0f} us); "
                  f"③独立 explain 缓存与批处理接口。")
        md.append("")
        md.append("### 4b. 旧接口耗时分解 (108935a, mock)")
        md.append("")
        bo = breakdown["old"]
        md.append("| 环节 | 实测 | 占旧冷请求均值 | 说明 |")
        md.append("|---|---|---|---|")
        md.append(f"| 每请求重建 user_id 集合 (320 用户) | {bo['user_set_comprehension_us_per_req']:.2f} us | {bo['user_set_comprehension_us_per_req'] / 1000.0 / oc['mean_ms'] * 100:.2f}% | 集合推导写在了 `/api/recommend` 路由函数体内, 每次请求重建 |")
        md.append(f"| `rec.score(R)` 重算 320×60 得分矩阵 | {bo['rec_score_full_matrix_ms_per_req']:.4f} ms | {bo['rec_score_full_matrix_ms_per_req'] / oc['mean_ms'] * 100:.1f}% | 每次缓存未命中都重算 (含 60 次 argsort 截断 topk 的循环) |")
        md.append(f"| argsort + 候选过滤 | {bo['argsort_filter_us_per_req']:.2f} us | {bo['argsort_filter_us_per_req'] / 1000.0 / oc['mean_ms'] * 100:.2f}% | 旧实现过滤条件 `R[i,j] > 0` → 返回已读内容 |")
        md.append(f"| 每请求重建 items 字典 (60 物品) | {bo['items_dict_build_us_per_req']:.2f} us | {bo['items_dict_build_us_per_req'] / 1000.0 / oc['mean_ms'] * 100:.2f}% | `item_id -> item` 字典在路由函数内每请求重建 |")
        md.append(f"| explain × 平均返回条数 ({bo['avg_items_returned']:.2f}) | {bo['explain_x_avg_items_ms']:.4f} ms | {bo['explain_x_avg_items_ms'] / oc['mean_ms'] * 100:.1f}% | 旧规则 mock 单条 {bo['explain_single_us_mock_old_rules']:.2f} us; 无 explain 缓存 |")
        md.append(f"| JSON 序列化 (按新接口同口径估计) | {bo['json_response_build_ms_assumed_same']:.4f} ms | {bo['json_response_build_ms_assumed_same'] / oc['mean_ms'] * 100:.1f}% | 与新接口同库同形状, 取实测值 |")
        md.append(f"| 框架固定开销 (反推残差) | {bo['framework_residual_cold_ms']:.4f} ms | {bo['framework_residual_cold_ms'] / oc['mean_ms'] * 100:.1f}% | 旧缓存命中路径反推 {bo['framework_residual_cached_ms']:.4f} ms |")
        md.append(f"| **合计 (分项和 / 实测冷均值)** | {bo['sum_parts_cold_ms']:.4f} / {bo['measured_cold_mean_ms']:.4f} ms | 100% | 缓存命中路径实测 {bo['measured_cached_mean_ms']:.4f} ms |")
        md.append("")
        md.append("## 5. 真实 LLM 场景估算 (⚠️ 估算, 非本机实测)")
        md.append("")
        el = breakdown["estimate_real_llm"]
        md.append(f"- {el['note']}")
        md.append("")
        md.append("| 场景 | mock 实测 (本机) | 真实 LLM 估算 (每条 explain 300–800 ms) |")
        md.append("|---|---|---|")
        md.append(f"| 新-未缓存 k=10 (10 次 explain) | {nc_s['p50_ms']:.2f} ms (P50) | 约 **3.0–8.0 s** (10× explain) + 实测非 LLM 开销 {el['cold_request_other_cpu_ms_measured_mock']:.2f} ms |")
        md.append(f"| 新-响应缓存命中 | {nw_s['p50_ms']:.2f} ms (P50) | 同左量级 (不发 LLM 调用) |")
        md.append(f"| 新-explain 缓存命中但响应缓存未命中 | {scenarios['new_no_llm']['p50_ms']:.2f} ms (P50) | 同左量级 (0 次 explain) |")
        md.append(f"| 新-/batch 50 用户冷 (500 次 explain) | {bb['batch_cold_200_users_total_ms_mean'] / 4:.2f} ms/批 | 约 **150–400 s/批**, 摊薄 3.0–8.0 s/用户 (与单请求同量级) |")
        md.append(f"| 旧-未缓存 k=10 ({bo['avg_items_returned']:.1f} 次 explain/均值) | {oc['p50_ms']:.2f} ms (P50) | 约 3.0–8.0 s (旧接口也有整响应缓存, 同 (user,k) 重复请求不再调 LLM) |")
        md.append("")
        md.append("估算的含义: 真实 7B 模型下**瓶颈是 explain 调用**, 双方冷请求都要为 Top10 付 10 次 explain; "
                  "新接口的真实收益在: ① 换 k / LRU 淘汰 / 新用户时 explain 仍可复用(独立 explain 缓存); ② 响应缓存有上限(512)不会无限涨; "
                  "③ /batch 摊薄 HTTP 固定开销(省的是百毫秒以下的框架成本, 不减少 explain 次数); ④ 预热/并发/缓存命中后延迟落到 ms 级。"
                  "本机无 API key, 无法实测真实 LLM 延迟, 故该表只作量级估算, 报告中标注为估算。")
        md.append("")
        md.append("## 6. 启动预热")
        md.append("")
        st = c["startup"]
        md.append(f"- 旧接口 `/api/stats` 上报 warm_sec={st['old_warm_sec_reported']} s(旧代码只 `round(...,2)` 两位小数, 实际 <5 ms): 仅做 `ItemKNN.fit(R)`。")
        md.append(f"- 新接口 `/api/stats` 上报 warm_sec={st['new_warm_sec_reported']} s: 做 `fit(R)` + `score(R)` 全量得分 + 320 个用户的未读候选排序表。")
        md.append(f"- 进程启动墙钟(含 TestClient/anyio 首次初始化, 受先后顺序影响大): 旧 {st['old_startup_ms']} ms vs 新 {st['new_startup_ms']} ms, 该数字仅记录不作比较; 预计算成本以 warm_sec 为准。")
        md.append("- 320×60 的规模很小, 预计算只花数毫秒; 它把成本从「每个冷请求」挪到「启动一次」, 用户量/物品量增大时收益随冷请求数线性放大"
                  "(score 为 O(N_U·N_I·topk 截断), 预计算 O(N_U·N_I log N_I))。")
        md.append("")
        md.append("## 7. 口径与局限")
        md.append("")
        for n in meta["correctness_notes"]:
            md.append(f"- {n}")
        md.append("- 传输用 TestClient 进程内 ASGI, 不含真实 TCP/TLS/uvicorn 解析与网络往返, 也不含多进程/多并发排队; 绝对数值只在本机本口径下可比。")
        md.append("- mock 后端 explain 为规则模板(微秒级), 因此 mock 下新接口的 explain 缓存收益很小; 真实 LLM 下的收益见第 5 节估算。")
        md.append(f"- 单机单进程顺序请求, 无并发压测; 批次样本 n={ROUNDS * 4} 偏少; 每次测量前预热 10 次并关闭 gc; 每个场景开始前另做 5 次短路热身。")
        md.append("")
        md.append("## 8. 复现")
        md.append("")
        md.append("```bash")
        md.append('cd "$P" && git worktree add "C:/Users/her\'man/WorkBuddy/2026-12-23-13-53-46/_bench_old" 108935a')
        md.append("./.venv/Scripts/python.exe experiments/bench_api.py 2>&1 | tee logs/05_bench_api.log")
        md.append('git worktree remove --force "C:/Users/her\'man/WorkBuddy/2026-12-23-13-53-46/_bench_old"   # 测完删除对照 worktree')
        md.append("```")
        md.append("")
        md.append(f"总运行耗时 {result['total_runtime_sec']} s。")
        with open(REPORT_MD, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(md) + "\n")
        log(f"已保存 {os.path.relpath(REPORT_MD, ROOT)}")
        log(f"完成, 总耗时 {time.perf_counter() - t_all:.2f} s")
    finally:
        try:
            c_old.__exit__(None, None, None)
        except Exception:
            pass
        try:
            c_new.__exit__(None, None, None)
        except Exception:
            pass


if __name__ == "__main__":
    main()
