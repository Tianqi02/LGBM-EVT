"""
step9_ablation_and_speed.py — 步骤九补充：9.2b 推理速度对比 + 9.3 消融实验
=========================================================================

补充老师要求中缺失的两部分：
  9.2b  推理速度对比（所有方法统一用 lgbm_final 模型，公平计时）
  9.3   消融实验（逐步取消模块，量化每个模块的贡献）

消融实验设计（老师要求：逐步取消各个模块，看哪部分起最大作用）：
  A. Closed-Set Only    — 仅 LightGBM 四分类，无任何拒绝机制
  B. + 1-p_max 拒绝     — 加入最简单的拒绝得分（不需要 Weibull）
  C. + Weibull (softmax) — 加入 Weibull EVT，但在 softmax 概率空间计算距离
  D. + Weibull (raw_score) — 完整方法：Weibull EVT 在 raw_score 空间计算距离

  每一步相比上一步增加一个模块，可以清晰看到：
    A→B：引入拒绝机制的价值
    B→C：引入 EVT 极值边界的价值
    C→D：改用 raw_score 空间的价值（本文核心贡献之一）

前提：
  ① results/step4_baseline.json          （步骤四）
  ② results/step9_best_config.json       （步骤 9.1）
  ③ models/lgbm_final.pkl                （步骤五）
  ④ data/processed/ 下的数据文件          （步骤二）
  ⑤ data/selected_features.json          （步骤五）

输出：
  results/step9_speed.json
  results/step9_ablation.json
  figures/step9_speed_comparison.png
  figures/step9_ablation.png

用法：
  python step9_ablation_and_speed.py
"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from weibull_module import (
    fit_weibull,
    predict_open_set,
    get_raw_scores,
)

warnings.filterwarnings("ignore")

DATA_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR    = ROOT / "figures"

for d in [RESULT_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLASS_MAP   = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
N_KNOWN     = 4
TARGET_FPR  = 0.05


# ──────────────────────── 工具函数 ────────────────────────────────────────

def load_df(stem):
    p = DATA_DIR / f"{stem}.parquet"
    c = DATA_DIR / f"{stem}.csv"
    if p.exists(): return pd.read_parquet(p)
    if c.exists(): return pd.read_csv(c)
    raise FileNotFoundError(f"{stem} 不存在")


def load_model(name="lgbm_final.pkl"):
    with open(MODEL_DIR / name, "rb") as f:
        return pickle.load(f)


def load_features():
    with open(ROOT / "data" / "selected_features.json") as f:
        return json.load(f)["all_features"]


def get_threshold(score_unknown, y_val, target_fpr=TARGET_FPR):
    """FPR ≤ target_fpr 约束选 T*"""
    normal_mask = (y_val == 0)
    for t in np.arange(0.05, 1.00, 0.01):
        t = round(t, 3)
        fpr = float((score_unknown[normal_mask] >= t).mean())
        if fpr <= target_fpr:
            return t
    return 0.99


def compute_metrics(y_true_a, score_unk_a, score_unk_b, proba_a, T_star):
    """统一评估：返回 (AUROC, UDR, Macro_F1, FPR)"""
    # AUROC
    scores_all = np.concatenate([score_unk_a, score_unk_b])
    labels_all = np.concatenate([np.zeros(len(score_unk_a)),
                                  np.ones(len(score_unk_b))])
    auroc = float(roc_auc_score(labels_all, scores_all))

    # T* 决策
    pred_a = np.where(score_unk_a >= T_star, N_KNOWN,
                      np.argmax(proba_a, axis=1))
    udr = float((score_unk_b >= T_star).mean())

    # Macro F1（已知类）
    valid = (pred_a != N_KNOWN)
    f1 = float(f1_score(y_true_a[valid], pred_a[valid],
                        labels=[0,1,2,3], average="macro",
                        zero_division=0)) if valid.sum() > 0 else 0.0

    # FPR
    fpr = float((pred_a[y_true_a == 0] == N_KNOWN).mean())

    return auroc, udr, f1, fpr


# ──────────────────────── Weibull softmax 空间 ────────────────────────────

def fit_weibull_softmax(model, X_train, y_train, tail_ratio=0.05, min_n=50):
    """在 softmax 概率空间计算距离并拟合 Weibull"""
    proba = model.predict_proba(X_train)
    n_cls = proba.shape[1]
    params = {}
    for i in range(n_cls):
        mask = (y_train == i)
        proba_i = proba[mask]
        n_i = len(proba_i)
        mu_prob = proba_i.mean(axis=0)
        dists = np.linalg.norm(proba_i - mu_prob, axis=1)
        m = min(max(min_n, int(n_i * tail_ratio)), n_i)
        extreme = np.sort(dists)[-m:]
        kappa, _, lam = stats.weibull_min.fit(extreme, floc=0)
        params[i] = {
            "kappa": float(kappa), "lambda_": float(lam),
            "mu_raw": mu_prob.tolist(),
            "mu_prob": mu_prob.tolist(),
            "n_train": int(n_i), "n_tail": int(m),
        }
    return params


def predict_open_set_softmax(model, wp, X, batch_size=10000):
    """softmax 空间的开放集预测（使用 CDF，与 raw_score 版本公式一致）"""
    proba = model.predict_proba(X)
    n, N = proba.shape
    scores = np.zeros((n, N + 1))
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xp = proba[s:e]
        order = np.argsort(-xp, axis=1)
        rank = np.empty_like(order)
        rank[np.arange(e-s)[:, None], order] = np.arange(1, N+1)
        for i_key, p in wp.items():
            i = int(i_key)
            mu = np.array(p["mu_raw"])
            lam = p["lambda_"]; kappa = p["kappa"]
            dist_i = np.linalg.norm(xp - mu, axis=1)
            exp_v = np.clip((dist_i/lam)**kappa if lam > 0
                            else np.zeros(e-s), 0, 700)
            w_val = 1.0 - np.exp(-exp_v)  # CDF
            weight = (N - rank[:, i]) / N
            scores[s:e, i] += xp[:, i] * (1.0 - weight * w_val)
            scores[s:e, N] += xp[:, i] * weight * w_val
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_s = np.exp(np.clip(shifted, -500, 0))
    P = exp_s / exp_s.sum(axis=1, keepdims=True)
    return np.argmax(P, axis=1), P


# ══════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 60)
    print("  Step 9 补充：推理速度对比 + 消融实验")
    print("═" * 60)

    # ── 加载公共资源 ──
    feat_cols = load_features()
    model     = load_model()

    df_train  = load_df("Train")
    df_val_k  = load_df("Val_known")
    df_test_a = load_df("Test_A")
    df_test_b = load_df("Test_B")

    X_train  = df_train[feat_cols].values.astype(np.float32)
    y_train  = df_train["class"].map(CLASS_MAP).values
    X_val_k  = df_val_k[feat_cols].values.astype(np.float32)
    y_val_k  = df_val_k["class"].map(CLASS_MAP).values
    X_test_a = df_test_a[feat_cols].values.astype(np.float32)
    y_test_a = df_test_a["class"].map(CLASS_MAP).values
    X_test_b = df_test_b[feat_cols].values.astype(np.float32)

    # 读取最优参数
    cfg_path = RESULT_DIR / "step9_best_config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)
        best_tr = cfg.get("best_tail_ratio", 0.05)
        T_star  = cfg.get("T_star", 0.24)
    else:
        best_tr = 0.05
        with open(RESULT_DIR / "step7_threshold.json") as f:
            T_star = json.load(f).get("T_star", 0.24)
    print(f"  最优 tail_ratio = {best_tr}  |  T* = {T_star}")

    # 预计算公共数据
    proba_val_k  = model.predict_proba(X_val_k)
    proba_test_a = model.predict_proba(X_test_a)

    # ══════════════════════════════════════════════════════════════════════
    # 9.2b  推理速度对比
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  9.2b  推理速度对比（所有方法统一用 lgbm_final）")
    print("═" * 60)

    # 用 1000 个样本做基准测试，重复 10 次取平均
    N_BENCH = 1000
    N_REPEAT = 10
    X_bench = X_test_a[:N_BENCH]

    # 预拟合 Weibull
    wp_raw = fit_weibull(model, X_train, y_train, tail_ratio=best_tr)
    wp_sm  = fit_weibull_softmax(model, X_train, y_train, tail_ratio=best_tr)

    speed_results = []

    # ① Closed-Set
    times = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        model.predict(X_bench)
        times.append(time.perf_counter() - t0)
    t_closed = np.median(times) * 1000  # ms
    speed_results.append({"method": "Closed-Set Only",
                          "time_ms_per_1k": round(t_closed, 2)})

    # ② 1-p_max
    times = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        proba = model.predict_proba(X_bench)
        _ = 1.0 - proba.max(axis=1)
        times.append(time.perf_counter() - t0)
    t_pmax = np.median(times) * 1000
    speed_results.append({"method": "1-p_max",
                          "time_ms_per_1k": round(t_pmax, 2)})

    # ③ Entropy
    times = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        proba = model.predict_proba(X_bench)
        H = -np.sum(proba * np.log(proba + 1e-12), axis=1)
        _ = H / np.log(proba.shape[1])
        times.append(time.perf_counter() - t0)
    t_ent = np.median(times) * 1000
    speed_results.append({"method": "Entropy",
                          "time_ms_per_1k": round(t_ent, 2)})

    # ④ Weibull (softmax)
    times = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        predict_open_set_softmax(model, wp_sm, X_bench)
        times.append(time.perf_counter() - t0)
    t_sm = np.median(times) * 1000
    speed_results.append({"method": "EVT-Softmax",
                          "time_ms_per_1k": round(t_sm, 2)})

    # ⑤ Weibull (raw_score) — 本方法
    times = []
    for _ in range(N_REPEAT):
        t0 = time.perf_counter()
        predict_open_set(model, wp_raw, X_bench)
        times.append(time.perf_counter() - t0)
    t_raw = np.median(times) * 1000
    speed_results.append({"method": "EVT-CDF (ours)",
                          "time_ms_per_1k": round(t_raw, 2)})

    # 打印速度表
    print(f"\n  推理速度（{N_BENCH} 样本，取 {N_REPEAT} 次中位数）：")
    print(f"  {'方法':<22} {'时间(ms/1K)':>12} {'相对基线':>10}")
    print(f"  {'-'*46}")
    for r in speed_results:
        ratio = r["time_ms_per_1k"] / speed_results[0]["time_ms_per_1k"]
        r["relative_to_baseline"] = round(ratio, 2)
        print(f"  {r['method']:<22} {r['time_ms_per_1k']:>12.2f} {ratio:>10.2f}x")

    # 保存
    with open(RESULT_DIR / "step9_speed.json", "w") as f:
        json.dump(speed_results, f, indent=2, ensure_ascii=False)
    print(f"\n  → results/step9_speed.json")

    # 速度对比图
    methods_s = [r["method"] for r in speed_results]
    times_s   = [r["time_ms_per_1k"] for r in speed_results]
    colors_s  = ["#94A3B8", "#60A5FA", "#34D399", "#FBBF24", "#EF4444"]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(range(len(methods_s)), times_s, color=colors_s,
                  edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(methods_s)))
    ax.set_xticklabels(methods_s, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Inference Time (ms / 1K samples)", fontsize=11)
    ax.set_title("9.2b  Inference Speed Comparison", fontsize=13)
    for bar, val in zip(bars, times_s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_speed_comparison.png", dpi=150)
    plt.close()
    print(f"  → figures/step9_speed_comparison.png")

    # ══════════════════════════════════════════════════════════════════════
    # 9.3  消融实验
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  9.3  消融实验（逐步添加模块）")
    print("═" * 60)

    ablation_results = []

    # ── A. Closed-Set Only ──
    print("\n  A. Closed-Set Only ...")
    with open(RESULT_DIR / "step4_baseline.json") as f:
        baseline = json.load(f)
    ablation_results.append({
        "config": "A. Closed-Set Only",
        "description": "LightGBM 四分类，无任何拒绝机制",
        "AUROC": None,
        "UDR": 0.0,
        "Macro_F1": baseline["macro_f1"],
        "FPR": 0.0,
        "time_ms_per_1k": speed_results[0]["time_ms_per_1k"],
    })
    print(f"    F1={baseline['macro_f1']:.4f}  UDR=0.0000")

    # ── B. + 1-p_max 拒绝 ──
    print("\n  B. + 1-p_max rejection ...")
    score_pmax_val = 1.0 - proba_val_k.max(axis=1)
    score_pmax_a   = 1.0 - proba_test_a.max(axis=1)
    score_pmax_b   = 1.0 - model.predict_proba(X_test_b).max(axis=1)
    T_pmax = get_threshold(score_pmax_val, y_val_k)
    auroc_b, udr_b, f1_b, fpr_b = compute_metrics(
        y_test_a, score_pmax_a, score_pmax_b, proba_test_a, T_pmax)
    ablation_results.append({
        "config": "B. + 1-p_max",
        "description": "加入 1-p_max 拒绝得分（无 Weibull）",
        "T_star": T_pmax,
        "AUROC": auroc_b,
        "UDR": udr_b,
        "Macro_F1": f1_b,
        "FPR": fpr_b,
        "time_ms_per_1k": speed_results[1]["time_ms_per_1k"],
    })
    print(f"    T*={T_pmax:.2f}  AUROC={auroc_b:.4f}  UDR={udr_b:.4f}  F1={f1_b:.4f}")

    # ── C. + Weibull (softmax 空间) ──
    print(f"\n  C. + Weibull EVT (softmax space, tail_ratio={best_tr}) ...")
    _, P_val_sm = predict_open_set_softmax(model, wp_sm, X_val_k)
    score_sm_val = P_val_sm[:, N_KNOWN]
    _, P_a_sm = predict_open_set_softmax(model, wp_sm, X_test_a)
    _, P_b_sm = predict_open_set_softmax(model, wp_sm, X_test_b)
    score_sm_a = P_a_sm[:, N_KNOWN]
    score_sm_b = P_b_sm[:, N_KNOWN]
    T_sm = get_threshold(score_sm_val, y_val_k)
    auroc_c, udr_c, f1_c, fpr_c = compute_metrics(
        y_test_a, score_sm_a, score_sm_b, proba_test_a, T_sm)
    ablation_results.append({
        "config": "C. + Weibull (softmax)",
        "description": "Weibull EVT 在 softmax 概率空间计算距离",
        "T_star": T_sm,
        "AUROC": auroc_c,
        "UDR": udr_c,
        "Macro_F1": f1_c,
        "FPR": fpr_c,
        "time_ms_per_1k": speed_results[3]["time_ms_per_1k"],
    })
    print(f"    T*={T_sm:.2f}  AUROC={auroc_c:.4f}  UDR={udr_c:.4f}  F1={f1_c:.4f}")

    # ── D. + Weibull (raw_score 空间) — 完整方法 ──
    print(f"\n  D. + Weibull EVT (raw_score space, tail_ratio={best_tr}) — Full Model ...")
    _, P_val_raw = predict_open_set(model, wp_raw, X_val_k)
    score_raw_val = P_val_raw[:, N_KNOWN]
    _, P_a_raw = predict_open_set(model, wp_raw, X_test_a)
    _, P_b_raw = predict_open_set(model, wp_raw, X_test_b)
    score_raw_a = P_a_raw[:, N_KNOWN]
    score_raw_b = P_b_raw[:, N_KNOWN]
    # 使用步骤七确定的 T*
    auroc_d, udr_d, f1_d, fpr_d = compute_metrics(
        y_test_a, score_raw_a, score_raw_b, proba_test_a, T_star)
    ablation_results.append({
        "config": "D. Full Model (ours)",
        "description": "Weibull EVT 在 raw_score 空间计算距离（完整方法）",
        "T_star": T_star,
        "AUROC": auroc_d,
        "UDR": udr_d,
        "Macro_F1": f1_d,
        "FPR": fpr_d,
        "time_ms_per_1k": speed_results[4]["time_ms_per_1k"],
    })
    print(f"    T*={T_star:.2f}  AUROC={auroc_d:.4f}  UDR={udr_d:.4f}  F1={f1_d:.4f}")

    # ── 保存 JSON ──
    with open(RESULT_DIR / "step9_ablation.json", "w") as f:
        json.dump(ablation_results, f, indent=2, ensure_ascii=False)
    print(f"\n  → results/step9_ablation.json")

    # ── 打印消融汇总表 ──
    print("\n  消融实验汇总：")
    print("  ┌─────────────────────────┬────────┬────────┬────────┬────────┬──────────┐")
    print("  │ Config                  │ AUROC  │  UDR   │  F1    │  FPR   │ Time(ms) │")
    print("  ├─────────────────────────┼────────┼────────┼────────┼────────┼──────────┤")
    for r in ablation_results:
        cfg = r["config"][:25].ljust(25)
        auroc = f"{r['AUROC']:.4f}" if r['AUROC'] is not None else "  N/A "
        print(f"  │ {cfg} │ {auroc} │ {r['UDR']:.4f} │ {r['Macro_F1']:.4f} │ {r['FPR']:.4f} │ {r['time_ms_per_1k']:>8.1f} │")
    print("  └─────────────────────────┴────────┴────────┴────────┴────────┴──────────┘")

    # ── 差值分析 ──
    print("\n  逐步贡献分析：")
    steps = [
        ("A→B", "引入拒绝机制", ablation_results[1], ablation_results[0]),
        ("B→C", "引入 Weibull EVT (softmax)", ablation_results[2], ablation_results[1]),
        ("C→D", "改用 raw_score 空间", ablation_results[3], ablation_results[2]),
    ]
    for label, desc, curr, prev in steps:
        d_udr = curr["UDR"] - prev["UDR"]
        d_auroc = (curr["AUROC"] or 0) - (prev["AUROC"] or 0)
        d_f1 = curr["Macro_F1"] - prev["Macro_F1"]
        print(f"  {label} ({desc}):")
        print(f"    ΔUDR={d_udr:+.4f}  ΔAUROC={d_auroc:+.4f}  ΔF1={d_f1:+.4f}")

    # ── 可视化 ──
    configs = [r["config"].replace("(ours)", "\n(ours)") for r in ablation_results]
    udrs    = [r["UDR"] for r in ablation_results]
    f1s     = [r["Macro_F1"] for r in ablation_results]
    times_a = [r["time_ms_per_1k"] for r in ablation_results]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors_ab = ["#94A3B8", "#60A5FA", "#FBBF24", "#EF4444"]

    # 图1：UDR
    ax = axes[0]
    bars = ax.bar(range(len(configs)), udrs, color=colors_ab, edgecolor="white")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel("UDR (Test_B)", fontsize=11)
    ax.set_title("Unknown Detection Rate", fontsize=12)
    for bar, val in zip(bars, udrs):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{val:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(udrs)*1.2+0.05)

    # 图2：Macro F1
    ax = axes[1]
    bars = ax.bar(range(len(configs)), f1s, color=colors_ab, edgecolor="white")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel("Macro F1 (Test_A)", fontsize=11)
    ax.set_title("Known-Class Classification", fontsize=12)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
                f"{val:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(min(f1s)-0.02, 1.005)

    # 图3：推理时间
    ax = axes[2]
    bars = ax.bar(range(len(configs)), times_a, color=colors_ab, edgecolor="white")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel("Inference Time (ms/1K)", fontsize=11)
    ax.set_title("Inference Speed", fontsize=12)
    for bar, val in zip(bars, times_a):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"{val:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.suptitle("9.3  Ablation Study: Contribution of Each Module", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_ablation.png", dpi=150)
    plt.close()
    print(f"\n  → figures/step9_ablation.png")

    print("\n" + "═" * 60)
    print("  ✓ 9.2b + 9.3 完成！")
    print("═" * 60)


if __name__ == "__main__":
    main()
