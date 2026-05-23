"""
Step 10 — 计算效率测量（轻量化指标补充实验，v2）
=================================================
v2 相对 v1 的增强：
  ✚ 加入 Song et al. DCNN [7] + CANIntelliIDS [8] 两个深度学习 baseline 的
    端到端推理延迟测量（CPU，单线程）
  ✚ 新增"轻量化代价对比"专项模块：模型大小 / 参数量 / RAM / GPU 需求
  ✚ 新增定性二元对比表（GPU dependency / ECU deployable）
  ✚ 新增对数刻度横向条形图突出数量级差异（图 D）
  ✚ 自动生成 LaTeX 表格 (results/step10_comparison_table.tex)，论文可直接 \\input{}

测量内容（v2 完整版）：
  1. 环境记录（CPU/RAM/OS/库版本）
  2. 模型体积（磁盘 + RSS）—— 五个方法 + 两个 DL baseline
  3. 端到端推理延迟（mean / median / P95 / P99）
     A1. Closed-set LightGBM (argmax)
     A2. pmax thresholding
     A3. Temperature scaling + pmax
     A4. Ours: EVT-CDF (LightGBM + Weibull)
     A5. Isolation Forest
     B1. Song et al. DCNN (CPU forward)        ← 新增/加强
     B2. CANIntelliIDS CNN+Attn-GRU (CPU forward) ← 新增
  4. Pipeline 阶段分解（仅 EVT-CDF）
  5. 吞吐量 vs batch size
  6. 检测延迟 T_det = T_inf + T_wait
  7. 轻量化代价综合对比表 (lightweight_comparison)

输出：
  results/step10_efficiency.json
  results/step10_comparison_table.tex     ← 论文 LaTeX 表格
  figures/step10_latency_violin.png         图 A：方法间延迟分布
  figures/step10_pipeline_breakdown.png     图 B：流水线阶段占比
  figures/step10_throughput.png             图 C：吞吐 vs batch size
  figures/step10_lightweight_comparison.png 图 D：轻量化代价对比 ← 新增

使用方法（macOS / Mac）：
  OMP_NUM_THREADS=1 python step10_efficiency_v2.py

  跑之前请：
    1. 关闭其他占 CPU 的程序
    2. 插上电源、关闭 "低电量模式" / Power Saver
    3. 等 30 秒让系统稳定再跑

依赖：
  pip install py-cpuinfo psutil torch matplotlib seaborn
"""

import os

# 必须在 import lightgbm / numpy / torch 之前设置！
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import gc
import json
import pickle
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import seaborn as sns

import lightgbm as lgb
import sklearn
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. 配置
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results"); RESULT_DIR.mkdir(exist_ok=True)
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)

LGBM_MODEL_PATH = MODEL_DIR / "lgbm_final.pkl"
LGBM_BASE_PATH = MODEL_DIR / "lgbm_base.pkl"
WEIBULL_PATH = MODEL_DIR / "weibull_params.json"
THRESHOLD_PATH = RESULT_DIR / "step7_threshold.json"
FEATURE_LOG_PATH = RESULT_DIR / "step5_feature_log.json"

# 测量参数
N_WARMUP = 500
N_TRIALS = 10000
BATCH_SIZES = [1, 32, 128, 1024]
THROUGHPUT_DURATION_S = 10.0

# DCNN / CANIntelliIDS 推理量级远大于 LGBM，缩减试验次数避免总耗时太长
N_TRIALS_DL = 2000
N_WARMUP_DL = 200

CAN_FRAME_RATE_HZ = 2000
WINDOW_STRIDE = 5

LABEL_MAP = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
IDX_TO_NAME = {v: k for k, v in LABEL_MAP.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 1. 环境记录
# ─────────────────────────────────────────────────────────────────────────────
def collect_env():
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "lightgbm": lgb.__version__,
        "sklearn": sklearn.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu_arch": platform.machine(),
        "cpu_count_phys": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        env["cpu_brand"] = info.get("brand_raw", "unknown")
    except Exception:
        env["cpu_brand"] = "unknown (install py-cpuinfo for details)"

    try:
        freq = psutil.cpu_freq()
        if freq:
            env["cpu_freq_mhz_current"] = round(freq.current, 1)
            env["cpu_freq_mhz_max"] = round(freq.max, 1) if freq.max else None
    except Exception:
        pass

    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        env["torch"] = "not installed"

    return env


# ─────────────────────────────────────────────────────────────────────────────
# 2. 加载工件
# ─────────────────────────────────────────────────────────────────────────────
def load_artifacts():
    print("加载模型与配置...")

    if LGBM_MODEL_PATH.exists():
        model_path = LGBM_MODEL_PATH
        print(f"  使用 lgbm_final.pkl（13 特征，部署版）")
    else:
        model_path = LGBM_BASE_PATH
        print(f"  使用 lgbm_base.pkl（21 特征，基线版）")

    with open(model_path, "rb") as f:
        lgbm_model = pickle.load(f)

    # 强制单线程
    try:
        lgbm_model.set_params(n_jobs=1)
    except Exception:
        pass
    try:
        lgbm_model._n_jobs = 1
        if hasattr(lgbm_model, "booster_"):
            lgbm_model.booster_.params["num_threads"] = 1
    except Exception:
        pass

    feat_log = json.load(open(FEATURE_LOG_PATH))
    if model_path == LGBM_MODEL_PATH:
        feat_cols = feat_log["final"]["features"]
    else:
        feat_cols = feat_log["baseline"]["features"]
    print(f"  特征维度: {len(feat_cols)}")

    weibull_params = {int(k): v for k, v in json.load(open(WEIBULL_PATH)).items()}
    print(f"  Weibull 参数已加载（{len(weibull_params)} 个类别）")

    threshold = None
    if THRESHOLD_PATH.exists():
        try:
            t_data = json.load(open(THRESHOLD_PATH))
            for key in ["T_star", "threshold", "best_threshold", "T", "tau", "epsilon"]:
                if key in t_data:
                    threshold = float(t_data[key])
                    print(f"  阈值 T* = {threshold:.4f}（key={key}）→ 阈值法")
                    break
        except Exception as e:
            print(f"  阈值文件解析失败: {e}")
    if threshold is None:
        print(f"  未找到阈值 → argmax 决策")

    return lgbm_model, feat_cols, weibull_params, threshold, model_path


def load_test_samples(feat_cols):
    for name in ["Test_A", "Val_known"]:
        for ext in ["parquet", "csv"]:
            p = DATA_DIR / f"{name}.{ext}"
            if p.exists():
                df = pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
                X = df[feat_cols].values.astype(np.float64)
                print(f"  延迟测量样本池: {name}  shape={X.shape}")
                return X
    raise FileNotFoundError("Test_A / Val_known 都不存在")


# ─────────────────────────────────────────────────────────────────────────────
# 3. 模型体积测量（含 DL baselines）
# ─────────────────────────────────────────────────────────────────────────────
def measure_footprint(model_path, dl_models=None):
    """测量模型磁盘大小 + RSS 增量。dl_models 是 dict: {name: torch_module}"""
    print("\n[3] 测量模型体积...")
    disk = {
        "lgbm_pkl_bytes": os.path.getsize(model_path),
        "lgbm_pkl_mb": round(os.path.getsize(model_path) / (1024 ** 2), 3),
        "weibull_json_bytes": os.path.getsize(WEIBULL_PATH),
        "weibull_json_kb": round(os.path.getsize(WEIBULL_PATH) / 1024, 3),
    }

    gc.collect()
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss

    with open(model_path, "rb") as f:
        _tmp_model = pickle.load(f)
    _tmp_weibull = json.load(open(WEIBULL_PATH))

    gc.collect()
    rss_after = proc.memory_info().rss

    runtime = {
        "rss_delta_bytes": rss_after - rss_before,
        "rss_delta_mb": round((rss_after - rss_before) / (1024 ** 2), 2),
    }

    del _tmp_model, _tmp_weibull
    gc.collect()

    print(f"  LightGBM pkl : {disk['lgbm_pkl_mb']:.2f} MB")
    print(f"  Weibull JSON : {disk['weibull_json_kb']:.2f} KB")
    print(f"  RSS 增量     : {runtime['rss_delta_mb']:.2f} MB")

    # DL baselines 模型大小
    dl_sizes = {}
    if dl_models:
        try:
            from simple_dcnn_baseline import count_params, estimate_model_size_mb
        except ImportError:
            count_params = lambda m: sum(p.numel() for p in m.parameters())
            estimate_model_size_mb = lambda m: count_params(m) * 4 / (1024 ** 2)

        for name, model in dl_models.items():
            if model is None:
                continue
            n_params = count_params(model)
            size_mb = estimate_model_size_mb(model)
            dl_sizes[name] = {
                "params": int(n_params),
                "size_mb_fp32": round(size_mb, 3),
            }
            print(f"  {name:15s}: {n_params:>12,} params, ≈{size_mb:.2f} MB (fp32)")

    return {**disk, **runtime, "dl_baselines": dl_sizes}


# ─────────────────────────────────────────────────────────────────────────────
# 4. 延迟统计辅助
# ─────────────────────────────────────────────────────────────────────────────
def latency_stats(latencies_ns):
    arr = np.asarray(latencies_ns, dtype=np.float64) / 1e6
    return {
        "n": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
    }


def warmup_and_measure(callable_fn, X_pool, n_warmup=N_WARMUP, n_trials=N_TRIALS):
    pool_size = len(X_pool)
    for i in range(n_warmup):
        callable_fn(X_pool[i % pool_size: i % pool_size + 1])
    latencies = np.empty(n_trials, dtype=np.int64)
    for i in range(n_trials):
        x = X_pool[i % pool_size: i % pool_size + 1]
        t0 = time.perf_counter_ns()
        callable_fn(x)
        t1 = time.perf_counter_ns()
        latencies[i] = t1 - t0
    return latencies


# ─────────────────────────────────────────────────────────────────────────────
# 5. 推理函数（LGBM 系列）
# ─────────────────────────────────────────────────────────────────────────────
def make_inference_functions(lgbm_model, weibull_params, threshold,
                             temperature=1.5, pmax_thr=0.5):
    n_class = len(weibull_params)
    mu_raw = np.array([weibull_params[i]["mu_raw"] for i in range(n_class)], dtype=np.float64)
    kappa = np.array([weibull_params[i]["kappa"] for i in range(n_class)], dtype=np.float64)
    lam = np.array([weibull_params[i]["lambda_"] for i in range(n_class)], dtype=np.float64)

    def infer_closed_set(x):
        proba = lgbm_model.predict_proba(x)
        return int(proba.argmax(axis=1)[0])

    def infer_pmax(x):
        proba = lgbm_model.predict_proba(x)
        p_max = proba.max(axis=1)[0]
        if p_max < pmax_thr:
            return n_class
        return int(proba.argmax(axis=1)[0])

    def infer_temp_scaling(x):
        raw = lgbm_model.predict(x, raw_score=True)
        scaled = raw / temperature
        ex = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        proba = ex / ex.sum(axis=1, keepdims=True)
        p_max = proba.max(axis=1)[0]
        if p_max < pmax_thr:
            return n_class
        return int(proba.argmax(axis=1)[0])

    def infer_evt_cdf(x):
        raw = lgbm_model.predict(x, raw_score=True)[0]
        proba = lgbm_model.predict_proba(x)[0]
        order = np.argsort(-proba)
        rank = np.empty(n_class, dtype=np.int64)
        rank[order] = np.arange(1, n_class + 1)
        weight = (n_class - rank) / n_class

        dists = np.linalg.norm(mu_raw - raw, axis=1)
        exp_v = np.clip((dists / lam) ** kappa, 0, 700)
        w_val = 1.0 - np.exp(-exp_v)

        scores = np.zeros(n_class + 1)
        scores[:n_class] = proba * (1.0 - weight * w_val)
        scores[n_class] = (proba * weight * w_val).sum()

        shifted = scores - scores.max()
        ex = np.exp(np.clip(shifted, -500, 0))
        P = ex / ex.sum()

        if threshold is not None:
            return n_class if P[n_class] > threshold else int(P[:n_class].argmax())
        return int(P.argmax())

    def infer_evt_cdf_breakdown(x):
        t0 = time.perf_counter_ns()
        raw = lgbm_model.predict(x, raw_score=True)[0]
        proba = lgbm_model.predict_proba(x)[0]
        t1 = time.perf_counter_ns()

        order = np.argsort(-proba)
        rank = np.empty(n_class, dtype=np.int64)
        rank[order] = np.arange(1, n_class + 1)
        weight = (n_class - rank) / n_class
        dists = np.linalg.norm(mu_raw - raw, axis=1)
        t2 = time.perf_counter_ns()

        exp_v = np.clip((dists / lam) ** kappa, 0, 700)
        w_val = 1.0 - np.exp(-exp_v)
        scores = np.zeros(n_class + 1)
        scores[:n_class] = proba * (1.0 - weight * w_val)
        scores[n_class] = (proba * weight * w_val).sum()
        shifted = scores - scores.max()
        ex = np.exp(np.clip(shifted, -500, 0))
        P = ex / ex.sum()
        if threshold is not None:
            _ = n_class if P[n_class] > threshold else int(P[:n_class].argmax())
        else:
            _ = int(P.argmax())
        t3 = time.perf_counter_ns()
        return t1 - t0, t2 - t1, t3 - t2

    return {
        "closed_set": infer_closed_set,
        "pmax": infer_pmax,
        "temp_scale": infer_temp_scaling,
        "evt_cdf": infer_evt_cdf,
        "evt_breakdown": infer_evt_cdf_breakdown,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. DL baseline 加载
# ─────────────────────────────────────────────────────────────────────────────
def load_dl_baselines():
    """加载 DCNN 和 CANIntelliIDS。返回 dict, 缺失则对应 value 为 None。"""
    dl = {"dcnn": None, "canintelliids": None}

    try:
        from simple_dcnn_baseline import (
            build_song_dcnn, build_canintelliids, count_params
        )
    except ImportError as e:
        print(f"\n  ⚠ 无法导入 simple_dcnn_baseline.py: {e}")
        print(f"     → 跳过深度学习 baseline 对比")
        return dl

    try:
        import torch
        torch.set_num_threads(1)

        dcnn = build_song_dcnn(num_classes=4)
        dcnn.eval()
        dl["dcnn"] = dcnn
        print(f"\n  ✓ Song DCNN 加载（参数量 {count_params(dcnn):,}）")

        canids = build_canintelliids(num_classes=4, in_features=11)
        canids.eval()
        dl["canintelliids"] = canids
        print(f"  ✓ CANIntelliIDS 加载（参数量 {count_params(canids):,}）")

    except Exception as e:
        print(f"\n  ⚠ DL baseline 加载失败: {e}")

    return dl


def measure_dl_latency(dl_models, n_trials=N_TRIALS_DL, n_warmup=N_WARMUP_DL):
    """单独测量 DL baseline 的 CPU forward 延迟。"""
    results = {}
    if not any(dl_models.values()):
        return results

    import torch

    if dl_models.get("dcnn") is not None:
        print(f"  [dcnn_cpu] 测量中（n_trials={n_trials}）...", end=" ", flush=True)
        model = dl_models["dcnn"]
        x = torch.randn(1, 1, 29, 29)
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x)
        latencies = np.empty(n_trials, dtype=np.int64)
        with torch.no_grad():
            for i in range(n_trials):
                t0 = time.perf_counter_ns()
                _ = model(x)
                t1 = time.perf_counter_ns()
                latencies[i] = t1 - t0
        results["dcnn_cpu"] = latency_stats(latencies)
        results["dcnn_cpu"]["raw_ms"] = (latencies / 1e6).tolist()
        print(f"mean={results['dcnn_cpu']['mean_ms']:.4f}ms  P99={results['dcnn_cpu']['p99_ms']:.4f}ms")

    if dl_models.get("canintelliids") is not None:
        print(f"  [canintelliids_cpu] 测量中（n_trials={n_trials}）...", end=" ", flush=True)
        model = dl_models["canintelliids"]
        x = torch.randn(1, 29, 11)
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x)
        latencies = np.empty(n_trials, dtype=np.int64)
        with torch.no_grad():
            for i in range(n_trials):
                t0 = time.perf_counter_ns()
                _ = model(x)
                t1 = time.perf_counter_ns()
                latencies[i] = t1 - t0
        results["canintelliids_cpu"] = latency_stats(latencies)
        results["canintelliids_cpu"]["raw_ms"] = (latencies / 1e6).tolist()
        print(f"mean={results['canintelliids_cpu']['mean_ms']:.4f}ms  "
              f"P99={results['canintelliids_cpu']['p99_ms']:.4f}ms")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 7. LGBM 系列方法延迟测量 + 流水线分解
# ─────────────────────────────────────────────────────────────────────────────
def measure_all_methods_latency(infer_fns, X_pool, iso_forest=None):
    print(f"\n[4a] LightGBM 系列方法单样本延迟"
          f"（warmup={N_WARMUP}, trials={N_TRIALS}）...")
    results = {}

    for name in ["closed_set", "pmax", "temp_scale", "evt_cdf"]:
        print(f"  [{name}] 测量中...", end=" ", flush=True)
        lat = warmup_and_measure(infer_fns[name], X_pool)
        results[name] = latency_stats(lat)
        results[name]["raw_ms"] = (lat / 1e6).tolist()
        print(f"mean={results[name]['mean_ms']:.4f}ms  "
              f"P99={results[name]['p99_ms']:.4f}ms")

    if iso_forest is not None:
        print(f"  [iso_forest] 测量中...", end=" ", flush=True)
        def infer_iso(x):
            return int(iso_forest.predict(x)[0])
        lat = warmup_and_measure(infer_iso, X_pool)
        results["iso_forest"] = latency_stats(lat)
        results["iso_forest"]["raw_ms"] = (lat / 1e6).tolist()
        print(f"mean={results['iso_forest']['mean_ms']:.4f}ms  "
              f"P99={results['iso_forest']['p99_ms']:.4f}ms")

    return results


def measure_pipeline_breakdown(infer_breakdown_fn, X_pool):
    print(f"\n[5] EVT-CDF 流水线分阶段延迟...")
    pool_size = len(X_pool)
    for i in range(N_WARMUP):
        infer_breakdown_fn(X_pool[i % pool_size: i % pool_size + 1])
    t_lgbm = np.empty(N_TRIALS, dtype=np.int64)
    t_dist = np.empty(N_TRIALS, dtype=np.int64)
    t_weib = np.empty(N_TRIALS, dtype=np.int64)
    for i in range(N_TRIALS):
        x = X_pool[i % pool_size: i % pool_size + 1]
        a, b, c = infer_breakdown_fn(x)
        t_lgbm[i] = a
        t_dist[i] = b
        t_weib[i] = c
    breakdown = {
        "lgbm_forward": latency_stats(t_lgbm),
        "distance_calc": latency_stats(t_dist),
        "weibull_cdf": latency_stats(t_weib),
    }
    breakdown["lgbm_forward"]["raw_ms"] = (t_lgbm / 1e6).tolist()
    breakdown["distance_calc"]["raw_ms"] = (t_dist / 1e6).tolist()
    breakdown["weibull_cdf"]["raw_ms"] = (t_weib / 1e6).tolist()
    print(f"  LGBM forward : {breakdown['lgbm_forward']['mean_ms']:.4f} ms")
    print(f"  Distance calc: {breakdown['distance_calc']['mean_ms']:.4f} ms")
    print(f"  Weibull CDF  : {breakdown['weibull_cdf']['mean_ms']:.4f} ms")
    return breakdown


def measure_throughput(lgbm_model, X_pool, batch_sizes=BATCH_SIZES,
                       duration_s=THROUGHPUT_DURATION_S):
    print(f"\n[6] 吞吐量（每个 batch size {duration_s}s）...")
    results = {}
    pool_size = len(X_pool)
    for bs in batch_sizes:
        if bs > pool_size:
            bs = pool_size
        for _ in range(50):
            _ = lgbm_model.predict_proba(X_pool[:bs])
        n_windows = 0
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < duration_s:
            _ = lgbm_model.predict_proba(X_pool[:bs])
            n_windows += bs
        elapsed = time.perf_counter() - t_start
        wps = n_windows / elapsed
        results[f"batch_{bs}"] = {
            "batch_size": bs,
            "windows_per_sec": wps,
            "frames_per_sec": wps * WINDOW_STRIDE,
            "elapsed_s": elapsed,
            "n_windows": n_windows,
        }
        print(f"  batch={bs:>4}: {wps:>10.1f} windows/s  "
              f"≈ {wps * WINDOW_STRIDE:>10.1f} frames/s")
    return results


def compute_detection_latency(t_inf_ms, frame_rate_hz=CAN_FRAME_RATE_HZ,
                              stride=WINDOW_STRIDE):
    frame_interval_ms = 1000.0 / frame_rate_hz
    t_wait_mean = (stride / 2.0) * frame_interval_ms
    t_wait_worst = stride * frame_interval_ms
    return {
        "assumptions": {
            "can_frame_rate_hz": frame_rate_hz,
            "window_stride": stride,
            "frame_interval_ms": frame_interval_ms,
        },
        "T_inf_ms": t_inf_ms,
        "T_wait_mean_ms": t_wait_mean,
        "T_wait_worst_ms": t_wait_worst,
        "T_det_mean_ms": t_inf_ms + t_wait_mean,
        "T_det_worst_ms": t_inf_ms + t_wait_worst,
    }


def fit_isolation_forest(feat_cols):
    p = DATA_DIR / "Train.parquet"
    if not p.exists():
        return None
    print("  训练 Isolation Forest（用于延迟对比）...")
    df = pd.read_parquet(p)
    if "label_enc" in df.columns:
        df_normal = df[df["label_enc"] == 0]
    else:
        df_normal = df
    X = df_normal[feat_cols].values
    if len(X) > 50000:
        X = X[np.random.RandomState(42).choice(len(X), 50000, replace=False)]
    iso = IsolationForest(n_estimators=100, n_jobs=1, random_state=42,
                          contamination=0.05)
    iso.fit(X)
    return iso


# ─────────────────────────────────────────────────────────────────────────────
# 8. 轻量化代价综合对比
# ─────────────────────────────────────────────────────────────────────────────
def build_lightweight_comparison(method_results, footprint, env):
    """整合所有维度的对比表：用于论文 Table。

    维度：
      - 模型大小 (MB)
      - 参数量 (params)
      - 单样本延迟 mean (ms)
      - 单样本延迟 P99 (ms)
      - 是否需要 GPU（部署时）
      - 是否可在 ECU(ARM Cortex-R/M) 部署
      - 是否具备未知类拒识能力
    """
    print("\n[7] 构建轻量化代价综合对比...")

    # LGBM 系列共享同一个底层模型
    lgbm_size_mb = footprint["lgbm_pkl_mb"]
    weibull_size_kb = footprint["weibull_json_kb"]

    # DL baseline 大小
    dl_sizes = footprint.get("dl_baselines", {})

    rows = []

    def _lat(name):
        if name in method_results:
            return method_results[name]["mean_ms"], method_results[name]["p99_ms"]
        return None, None

    # 1. Closed-set LightGBM
    m_mean, m_p99 = _lat("closed_set")
    rows.append({
        "method": "Closed-set LightGBM",
        "size_mb": lgbm_size_mb,
        "params_M": None,  # LGBM 用树叶数，不用参数量直接对比
        "latency_mean_ms": m_mean,
        "latency_p99_ms": m_p99,
        "needs_gpu": False,
        "ecu_deployable": True,
        "rejects_unknown": False,
        "category": "Lightweight",
    })

    # 2. pmax / temp_scale 跟 closed-set 共享模型
    for nm, disp in [("pmax", "pmax thresholding"),
                     ("temp_scale", "Temperature scaling")]:
        m_mean, m_p99 = _lat(nm)
        rows.append({
            "method": disp,
            "size_mb": lgbm_size_mb,
            "params_M": None,
            "latency_mean_ms": m_mean,
            "latency_p99_ms": m_p99,
            "needs_gpu": False,
            "ecu_deployable": True,
            "rejects_unknown": True,
            "category": "Lightweight",
        })

    # 3. Ours
    m_mean, m_p99 = _lat("evt_cdf")
    rows.append({
        "method": "Ours (LightGBM + Weibull EVT)",
        "size_mb": lgbm_size_mb + weibull_size_kb / 1024,
        "params_M": None,
        "latency_mean_ms": m_mean,
        "latency_p99_ms": m_p99,
        "needs_gpu": False,
        "ecu_deployable": True,
        "rejects_unknown": True,
        "category": "Lightweight",
    })

    # 4. Isolation Forest
    m_mean, m_p99 = _lat("iso_forest")
    if m_mean is not None:
        rows.append({
            "method": "Isolation Forest",
            "size_mb": None,  # 没存到磁盘；可后期补
            "params_M": None,
            "latency_mean_ms": m_mean,
            "latency_p99_ms": m_p99,
            "needs_gpu": False,
            "ecu_deployable": True,
            "rejects_unknown": True,  # 二分类异常
            "category": "Lightweight",
        })

    # 5. DCNN
    m_mean, m_p99 = _lat("dcnn_cpu")
    if m_mean is not None and "dcnn" in dl_sizes:
        rows.append({
            "method": "Song et al. DCNN [7]",
            "size_mb": dl_sizes["dcnn"]["size_mb_fp32"],
            "params_M": round(dl_sizes["dcnn"]["params"] / 1e6, 3),
            "latency_mean_ms": m_mean,
            "latency_p99_ms": m_p99,
            "needs_gpu": True,
            "ecu_deployable": False,
            "rejects_unknown": False,
            "category": "Deep Learning",
        })

    # 6. CANIntelliIDS
    m_mean, m_p99 = _lat("canintelliids_cpu")
    if m_mean is not None and "canintelliids" in dl_sizes:
        rows.append({
            "method": "CANIntelliIDS [8]",
            "size_mb": dl_sizes["canintelliids"]["size_mb_fp32"],
            "params_M": round(dl_sizes["canintelliids"]["params"] / 1e6, 3),
            "latency_mean_ms": m_mean,
            "latency_p99_ms": m_p99,
            "needs_gpu": True,
            "ecu_deployable": False,
            "rejects_unknown": False,
            "category": "Deep Learning",
        })

    return rows


def write_latex_table(rows, fpath):
    """生成 LaTeX 表格供论文使用。"""
    lines = [
        r"% Auto-generated by step10_efficiency_v2.py",
        r"% Single-threaded CPU inference, OMP_NUM_THREADS=1",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Lightweight-cost comparison: proposed method vs deep-learning baselines.}",
        r"\label{tab:lightweight_comparison}",
        r"\small",
        r"\begin{tabular}{lrrrrcc}",
        r"\toprule",
        r"Method & Size & Latency$_\text{mean}$ & Latency$_\text{P99}$ "
        r"& Params & GPU & ECU \\",
        r" & (MB) & (ms) & (ms) & (M) & needed & deployable \\",
        r"\midrule",
    ]
    last_cat = None
    for r in rows:
        if r["category"] != last_cat:
            if last_cat is not None:
                lines.append(r"\midrule")
            last_cat = r["category"]
        size = f"{r['size_mb']:.2f}" if r['size_mb'] is not None else "--"
        l_mean = f"{r['latency_mean_ms']:.4f}" if r['latency_mean_ms'] is not None else "--"
        l_p99 = f"{r['latency_p99_ms']:.4f}" if r['latency_p99_ms'] is not None else "--"
        params = f"{r['params_M']:.3f}" if r['params_M'] is not None else "--"
        gpu = r"\ding{55}" if not r['needs_gpu'] else r"\ding{51}"
        ecu = r"\ding{51}" if r['ecu_deployable'] else r"\ding{55}"
        # 转义 method 名中的特殊字符
        method = r['method'].replace("_", r"\_").replace("&", r"\&")
        lines.append(f"  {method} & {size} & {l_mean} & {l_p99} "
                     f"& {params} & {gpu} & {ecu} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    fpath.write_text("\n".join(lines), encoding="utf-8")
    print(f"  → LaTeX 表格: {fpath}")


def print_lightweight_table(rows):
    """控制台打印综合对比表。"""
    print("\n" + "=" * 100)
    print("  轻量化代价综合对比")
    print("=" * 100)
    print(f"  {'Method':<35} {'Size(MB)':>9} {'Params(M)':>10} "
          f"{'Mean(ms)':>10} {'P99(ms)':>10} {'GPU':>5} {'ECU':>5}")
    print("  " + "-" * 96)
    last_cat = None
    for r in rows:
        if r["category"] != last_cat:
            print(f"  --- {r['category']} ---")
            last_cat = r["category"]
        size = f"{r['size_mb']:.2f}" if r['size_mb'] is not None else "--"
        params = f"{r['params_M']:.3f}" if r['params_M'] is not None else "--"
        l_mean = f"{r['latency_mean_ms']:.4f}" if r['latency_mean_ms'] is not None else "--"
        l_p99 = f"{r['latency_p99_ms']:.4f}" if r['latency_p99_ms'] is not None else "--"
        gpu = "Yes" if r['needs_gpu'] else "No"
        ecu = "Yes" if r['ecu_deployable'] else "No"
        print(f"  {r['method']:<35} {size:>9} {params:>10} "
              f"{l_mean:>10} {l_p99:>10} {gpu:>5} {ecu:>5}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 9. 绘图
# ─────────────────────────────────────────────────────────────────────────────
METHOD_DISPLAY_NAMES = {
    "closed_set": "Closed-set\nLightGBM",
    "pmax": "pmax\nthresholding",
    "temp_scale": "Temp.\nscaling",
    "evt_cdf": "Ours\n(EVT-CDF)",
    "iso_forest": "Isolation\nForest",
    "dcnn_cpu": "Song DCNN\n[7] (CPU)",
    "canintelliids_cpu": "CANIntelliIDS\n[8] (CPU)",
}
METHOD_ORDER = ["closed_set", "pmax", "temp_scale", "evt_cdf",
                "iso_forest", "dcnn_cpu", "canintelliids_cpu"]


def plot_latency_violin(method_results, fig_path):
    """图 A：方法间延迟分布 — 上下两栏布局以突出数量级差距。

    上栏：所有方法的延迟分布 violin（log scale），看分布形状。
    下栏：mean 延迟的横向条形图（log scale），带数值标注，
          直接读出"快多少倍"。
    """
    rows = []
    for m in METHOD_ORDER:
        if m not in method_results:
            continue
        for v in method_results[m]["raw_ms"]:
            rows.append({"method": METHOD_DISPLAY_NAMES[m],
                         "latency_ms": v,
                         "is_dl": m in ("dcnn_cpu", "canintelliids_cpu")})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9),
                             gridspec_kw={"height_ratios": [1.3, 1]})

    # 上：violin
    ax = axes[0]
    palette = {}
    for m in METHOD_ORDER:
        if m not in method_results:
            continue
        is_dl = m in ("dcnn_cpu", "canintelliids_cpu")
        palette[METHOD_DISPLAY_NAMES[m]] = "#d65f5f" if is_dl else "#4878cf"
    sns.violinplot(data=df, x="method", y="latency_ms", ax=ax,
                   inner="quartile", cut=0, palette=palette)
    ax.set_yscale("log")
    ax.set_ylabel("Per-window latency (ms, log scale)", fontsize=11)
    ax.set_xlabel("")
    ax.set_title("(a) Inference Latency Distribution by Method "
                 "(single-threaded CPU)", fontsize=12, loc="left")
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), fontsize=9)

    # 下：mean 横向条形图，带 "Nx slower than Ours" 标注
    ax = axes[1]
    methods = []
    means = []
    is_dls = []
    for m in METHOD_ORDER:
        if m not in method_results:
            continue
        methods.append(METHOD_DISPLAY_NAMES[m].replace("\n", " "))
        means.append(method_results[m]["mean_ms"])
        is_dls.append(m in ("dcnn_cpu", "canintelliids_cpu"))

    ours_mean = method_results.get("evt_cdf", {}).get("mean_ms")
    colors = ["#d65f5f" if d else "#4878cf" for d in is_dls]
    y_pos = np.arange(len(methods))

    bars = ax.barh(y_pos, means, color=colors,
                   edgecolor="white", linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Mean per-window latency (ms, log scale)", fontsize=11)
    ax.set_title("(b) Mean Latency with Speed-Up Ratio "
                 "(Ours = LightGBM + Weibull EVT)",
                 fontsize=12, loc="left")
    ax.grid(True, axis="x", alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)

    # 注释每条柱子: 数值 + (vs Ours)
    xmax = max(means) * 1.5
    for bar, val, m_name in zip(bars, means, methods):
        ratio = val / ours_mean if ours_mean else 1.0
        if "Ours" in m_name:
            txt = f"{val:.4f} ms"
        else:
            txt = f"{val:.4f} ms  ({ratio:.1f}× slower)" if ratio >= 1.0 \
                else f"{val:.4f} ms  ({1/ratio:.1f}× faster)"
        ax.text(val * 1.15, bar.get_y() + bar.get_height() / 2,
                txt, va="center", fontsize=9)
    ax.set_xlim(min(means) * 0.5, xmax * 1.5)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → 图 A: {fig_path}")


def plot_pipeline_breakdown(breakdown, fig_path):
    stages = ["lgbm_forward", "distance_calc", "weibull_cdf"]
    stage_labels = ["LightGBM forward", "Distance computation", "Weibull CDF"]
    colors = ["#4878cf", "#e09f3e", "#6acc65"]

    means = [breakdown[s]["mean_ms"] for s in stages]
    medians = [breakdown[s]["median_ms"] for s in stages]
    p99s = [breakdown[s]["p99_ms"] for s in stages]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    bottom = 0
    for v, lbl, c in zip(means, stage_labels, colors):
        ax.bar(["Mean"], [v], bottom=bottom, color=c,
               label=f"{lbl}: {v:.4f} ms",
               edgecolor="white", linewidth=1.5)
        bottom += v
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title("EVT-CDF Pipeline Stage Breakdown (mean)", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    x = np.arange(len(stages))
    width = 0.27
    ax.bar(x - width, means, width, label="Mean", color="#4878cf")
    ax.bar(x, medians, width, label="Median", color="#6acc65")
    ax.bar(x + width, p99s, width, label="P99", color="#d65f5f")
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=10)
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title("Per-Stage Latency Statistics", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → 图 B: {fig_path}")


def plot_throughput(throughput_results, fig_path):
    bss = sorted([v["batch_size"] for v in throughput_results.values()])
    wps = [throughput_results[f"batch_{b}"]["windows_per_sec"] for b in bss]
    fps = [throughput_results[f"batch_{b}"]["frames_per_sec"] for b in bss]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    color1 = "#4878cf"
    ax1.plot(bss, wps, "o-", color=color1, linewidth=2, markersize=9,
             label="Windows / sec")
    ax1.set_xscale("log")
    ax1.set_xlabel("Batch size", fontsize=11)
    ax1.set_ylabel("Windows / second", color=color1, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_xticks(bss)
    ax1.set_xticklabels(bss)

    ax2 = ax1.twinx()
    color2 = "#d65f5f"
    ax2.plot(bss, fps, "s--", color=color2, linewidth=2, markersize=9,
             label=f"Frames / sec (×{WINDOW_STRIDE})")
    ax2.set_ylabel(f"Equivalent CAN frames / second",
                   color=color2, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.axhline(CAN_FRAME_RATE_HZ, color="gray", linestyle=":", alpha=0.7,
                label=f"Typical CAN rate ({CAN_FRAME_RATE_HZ} fps)")

    ax1.set_title("Throughput vs Batch Size (single-threaded CPU)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15), fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → 图 C: {fig_path}")


def plot_lightweight_comparison(rows, fig_path):
    """图 D：模型大小 + 推理延迟双指标，水平条形图，对数刻度。

    用 2×1 横向布局：左 = 模型大小，右 = 推理延迟（mean）。
    标记是否需要 GPU（颜色区分）。
    """
    # 过滤含数据的行
    rows_with_size = [r for r in rows if r['size_mb'] is not None]
    rows_with_lat = [r for r in rows if r['latency_mean_ms'] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, 0.6 * len(rows))))

    # 左：模型大小
    ax = axes[0]
    methods = [r['method'] for r in rows_with_size]
    sizes = [r['size_mb'] for r in rows_with_size]
    colors = ["#d65f5f" if r['needs_gpu'] else "#4878cf"
              for r in rows_with_size]

    y_pos = np.arange(len(methods))
    bars = ax.barh(y_pos, sizes, color=colors, edgecolor="white",
                   linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Model size (MB, log scale)", fontsize=11)
    ax.set_title("Model Footprint", fontsize=12)
    for bar, val in zip(bars, sizes):
        ax.text(val * 1.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} MB", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)

    # 右：推理延迟 mean
    ax = axes[1]
    methods = [r['method'] for r in rows_with_lat]
    lats = [r['latency_mean_ms'] for r in rows_with_lat]
    colors = ["#d65f5f" if r['needs_gpu'] else "#4878cf"
              for r in rows_with_lat]

    y_pos = np.arange(len(methods))
    bars = ax.barh(y_pos, lats, color=colors, edgecolor="white",
                   linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Inference latency (ms, log scale)", fontsize=11)
    ax.set_title("Per-Window Inference Latency (mean, single-thread CPU)",
                 fontsize=12)
    for bar, val in zip(bars, lats):
        ax.text(val * 1.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f} ms", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)

    # 全局图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4878cf", label="CPU-only (lightweight)"),
        Patch(facecolor="#d65f5f", label="GPU-recommended (deep learning)"),
    ]
    fig.legend(handles=legend_elements, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=10,
               frameon=False)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → 图 D: {fig_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. 主流程
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 64)
    print("  Step 10 v2 — 计算效率 + 轻量化代价综合对比")
    print("=" * 64)

    print("\n[1] 环境记录...")
    env = collect_env()
    for k, v in env.items():
        print(f"  {k:>22}: {v}")

    print("\n[2] 加载模型...")
    lgbm_model, feat_cols, weibull_params, threshold, model_path = load_artifacts()
    X_pool = load_test_samples(feat_cols)

    # DL baselines（提前加载，让 footprint 测量也能拿到大小）
    dl_models = load_dl_baselines()

    # 3. 体积
    footprint = measure_footprint(model_path, dl_models=dl_models)

    # 4. LGBM 系列方法延迟
    iso = fit_isolation_forest(feat_cols)
    infer_fns = make_inference_functions(lgbm_model, weibull_params, threshold)
    method_results = measure_all_methods_latency(infer_fns, X_pool, iso)

    # 4b. DL baseline 延迟
    print(f"\n[4b] 深度学习 baseline 推理延迟"
          f"（warmup={N_WARMUP_DL}, trials={N_TRIALS_DL}）...")
    dl_results = measure_dl_latency(dl_models)
    method_results.update(dl_results)

    # 5. 流水线分解
    breakdown = measure_pipeline_breakdown(infer_fns["evt_breakdown"], X_pool)

    # 6. 吞吐量
    throughput = measure_throughput(lgbm_model, X_pool)

    # 7. 检测延迟
    t_det = compute_detection_latency(
        t_inf_ms=method_results["evt_cdf"]["mean_ms"],
        frame_rate_hz=CAN_FRAME_RATE_HZ,
        stride=WINDOW_STRIDE,
    )
    print(f"\n[7a] 检测延迟（T_det = T_inf + T_wait）")
    print(f"  T_inf (EVT-CDF mean): {t_det['T_inf_ms']:.4f} ms")
    print(f"  T_wait (mean / worst): "
          f"{t_det['T_wait_mean_ms']:.2f} / {t_det['T_wait_worst_ms']:.2f} ms")
    print(f"  T_det (mean / worst):  "
          f"{t_det['T_det_mean_ms']:.2f} / {t_det['T_det_worst_ms']:.2f} ms")

    # 7b. 综合对比表
    comparison_rows = build_lightweight_comparison(method_results, footprint, env)
    print_lightweight_table(comparison_rows)

    # LaTeX 表
    write_latex_table(comparison_rows, RESULT_DIR / "step10_comparison_table.tex")

    # 8. 绘图
    print("\n[8] 生成图表...")
    plot_latency_violin(method_results, FIG_DIR / "step10_latency_violin.png")
    plot_pipeline_breakdown(breakdown, FIG_DIR / "step10_pipeline_breakdown.png")
    plot_throughput(throughput, FIG_DIR / "step10_throughput.png")
    plot_lightweight_comparison(comparison_rows,
                                FIG_DIR / "step10_lightweight_comparison.png")

    # 9. 保存 JSON
    print("\n[9] 保存结果 JSON...")
    method_results_lite = {
        m: {k: v for k, v in stats.items() if k != "raw_ms"}
        for m, stats in method_results.items()
    }
    breakdown_lite = {
        s: {k: v for k, v in stats.items() if k != "raw_ms"}
        for s, stats in breakdown.items()
    }

    out = {
        "version": "step10_efficiency_v2",
        "config": {
            "n_warmup": N_WARMUP,
            "n_trials": N_TRIALS,
            "n_warmup_dl": N_WARMUP_DL,
            "n_trials_dl": N_TRIALS_DL,
            "batch_sizes": BATCH_SIZES,
            "throughput_dur_s": THROUGHPUT_DURATION_S,
            "can_frame_rate_hz": CAN_FRAME_RATE_HZ,
            "window_stride": WINDOW_STRIDE,
            "single_threaded": True,
            "model_used": str(model_path),
            "n_features": len(feat_cols),
            "threshold_T_star": threshold,
            "decision_logic": "threshold" if threshold is not None else "argmax",
            "dl_baselines_loaded": [
                k for k, v in dl_models.items() if v is not None
            ],
        },
        "environment": env,
        "footprint": footprint,
        "method_latency": method_results_lite,
        "pipeline_breakdown": breakdown_lite,
        "throughput": throughput,
        "detection_latency": t_det,
        "lightweight_comparison": comparison_rows,
    }
    out_path = RESULT_DIR / "step10_efficiency.json"
    json.dump(out, open(out_path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"  → {out_path}")

    # 终汇总
    print("\n" + "=" * 64)
    print("  汇总（单样本端到端延迟，单线程 CPU）")
    print("=" * 64)
    print(f"  {'Method':<22} {'Mean(ms)':>12} {'P95(ms)':>12} {'P99(ms)':>12}")
    print(f"  {'-' * 60}")
    for m in METHOD_ORDER:
        if m not in method_results:
            continue
        s = method_results[m]
        disp = METHOD_DISPLAY_NAMES[m].replace(chr(10), " ")
        print(f"  {disp:<22} "
              f"{s['mean_ms']:>12.4f} {s['p95_ms']:>12.4f} {s['p99_ms']:>12.4f}")
    print()

    # 关键 take-away
    if "evt_cdf" in method_results and "dcnn_cpu" in method_results:
        ratio_dcnn = method_results["dcnn_cpu"]["mean_ms"] / \
                     method_results["evt_cdf"]["mean_ms"]
        print(f"  Ours vs Song DCNN: 推理延迟 ↓ {ratio_dcnn:.1f}× "
              f"({method_results['evt_cdf']['mean_ms']:.3f} ms vs "
              f"{method_results['dcnn_cpu']['mean_ms']:.3f} ms)")
    if "evt_cdf" in method_results and "canintelliids_cpu" in method_results:
        ratio_can = method_results["canintelliids_cpu"]["mean_ms"] / \
                    method_results["evt_cdf"]["mean_ms"]
        print(f"  Ours vs CANIntelliIDS: 推理延迟 ↓ {ratio_can:.1f}× "
              f"({method_results['evt_cdf']['mean_ms']:.3f} ms vs "
              f"{method_results['canintelliids_cpu']['mean_ms']:.3f} ms)")
    print(f"  模型体积: LGBM={footprint['lgbm_pkl_mb']:.2f} MB  "
          f"+  Weibull={footprint['weibull_json_kb']:.2f} KB")
    if footprint.get("dl_baselines"):
        for name, info in footprint["dl_baselines"].items():
            print(f"             {name:15s}={info['size_mb_fp32']:.2f} MB "
                  f"({info['params']:,} params)")
    print()


if __name__ == "__main__":
    main()