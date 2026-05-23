"""
step9_comparison.py — 步骤九 9.2 横向对比实验
==============================================
五种方法统一在 Test_A / Test_B 上评估，共用 lgbm_final.pkl：
  ① Closed-Set Only（LightGBM，无拒绝机制）
  ② 1-p_max
  ③ Entropy
  ④ OpenMax 原版（softmax 空间，对照本方法 logit 改进）
  ⑤ 本方法（EVT CDF + logit 空间，最优 tail_ratio）

前提：step9_analysis.py 已运行，results/step9_best_config.json 存在。

输出：
  results/step9_comparison.json
  figures/step9_comparison_udr.png
  figures/step9_comparison_auroc.png
"""
import json
import pickle
import sys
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
    entropy_unknown_score,
    load_weibull_params,
    get_raw_scores,
)

warnings.filterwarnings("ignore")

DATA_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR    = ROOT / "figures"

for d in [RESULT_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLASS_MAP     = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
CLASS_NAMES   = ["Normal", "DoS", "Fuzzy", "RPM"]
UNKNOWN_IDX   = 4      # P_matrix 第 4 列 / labels 值 4 = Unknown
N_KNOWN       = 4      # 已知类数量
TARGET_FPR    = 0.05   # FPR 约束阈值


# ──────────────────────── 工具函数 ────────────────────────────────────────

def load_df(stem: str) -> pd.DataFrame:
    p = DATA_DIR / f"{stem}.parquet"
    c = DATA_DIR / f"{stem}.csv"
    if p.exists(): return pd.read_parquet(p)
    if c.exists(): return pd.read_csv(c)
    raise FileNotFoundError(f"{stem}.parquet/.csv 均不存在")


def load_model(name="lgbm_final.pkl"):
    with open(MODEL_DIR / name, "rb") as f:
        return pickle.load(f)


def load_features() -> list:
    with open(ROOT / "data" / "selected_features.json") as f:
        return json.load(f)["all_features"]


def get_threshold_fpr(score_unknown: np.ndarray,
                      y_val: np.ndarray,
                      target_fpr=TARGET_FPR,
                      thr_grid=None) -> float:
    """
    在 Val_known 上以 FPR ≤ target_fpr 约束确定阈值 T*。
    score_unknown: P_unknown 得分（越高越可能是未知类）。
    """
    if thr_grid is None:
        thr_grid = np.round(np.arange(0.05, 1.00, 0.01), 3)
    normal_mask = (y_val == 0)
    for t in thr_grid:
        fpr = float((score_unknown[normal_mask] >= t).mean())
        if fpr <= target_fpr:
            return float(t)
    return float(thr_grid[-1])


def evaluate_on_test(y_true_a: np.ndarray,
                     score_unk_a: np.ndarray,
                     score_unk_b: np.ndarray,
                     proba_a: np.ndarray,
                     T_star: float,
                     method_name: str) -> dict:
    """
    统一评估函数：
    - argmax 决策：直接用 proba_a（4 类）的 argmax，UDR = score_unk_b 前 T* 比例
    - T* 决策：若 score ≥ T* 则判 Unknown
    - AUROC：score_unk_b（Gear=1） vs score_unk_a（已知类=0）
    """
    # ── argmax 决策（4 类，不含 Unknown） ──
    pred_argmax = np.argmax(proba_a, axis=1)
    f1_argmax   = float(f1_score(y_true_a, pred_argmax,
                                 labels=[0,1,2,3], average="macro",
                                 zero_division=0))
    per_class_f1_argmax = {
        cls: float(f1_score(y_true_a, pred_argmax,
                            labels=[idx], average="macro", zero_division=0))
        for idx, cls in enumerate(CLASS_NAMES)
    }
    fpr_argmax = float(((pred_argmax[y_true_a == 0]) != 0).mean())

    # ── T* 决策 ──
    pred_tstar = np.where(score_unk_a >= T_star,
                          UNKNOWN_IDX,
                          np.argmax(proba_a, axis=1))
    valid_mask = (pred_tstar != UNKNOWN_IDX)
    if valid_mask.sum() > 0:
        f1_tstar = float(f1_score(
            y_true_a[valid_mask], pred_tstar[valid_mask],
            labels=[0,1,2,3], average="macro", zero_division=0))
    else:
        f1_tstar = 0.0

    fpr_tstar_unk = float((score_unk_a[y_true_a == 0] >= T_star).mean())
    udr_tstar     = float((score_unk_b >= T_star).mean())

    # ── UDR argmax 用于「Closed-Set」（score 没有语义，以任意非0预测代替） ──
    # 对于有 Unknown 列的方法，用 T* 决策 UDR；否则（Closed-Set）单独处理
    # 统一接口：argmax UDR 也用 T* 分数估计
    udr_argmax = udr_tstar   # 对非 Closed-Set 方法保持一致

    # ── AUROC ──
    scores_all = np.concatenate([score_unk_a, score_unk_b])
    labels_all = np.concatenate([np.zeros(len(score_unk_a)),
                                  np.ones(len(score_unk_b))])
    try:
        auroc = float(roc_auc_score(labels_all, scores_all))
    except Exception:
        auroc = float("nan")

    return {
        "method": method_name,
        "T_star": float(T_star),
        "auroc": auroc,
        "argmax_decision": {
            "Test_A_macro_f1": f1_argmax,
            "Test_A_per_class_f1": per_class_f1_argmax,
            "Test_A_fpr": fpr_argmax,
        },
        "threshold_decision": {
            "Test_A_macro_f1": f1_tstar,
            "Test_A_fpr_to_unknown": fpr_tstar_unk,
            "Test_B_udr": udr_tstar,
        },
    }


# ══════════════════════════════════════════════════════════════════════════
# OpenMax softmax 空间（④ 对照方法）
# ══════════════════════════════════════════════════════════════════════════

def fit_weibull_softmax(model, X_train, y_train, tail_ratio=0.05, min_n=50):
    """
    OpenMax 原版：在 softmax 概率空间计算距离（对照步骤 6.0 描述）。
    """
    proba = model.predict_proba(X_train)
    n_cls = proba.shape[1]
    params = {}
    for i in range(n_cls):
        mask   = (y_train == i)
        proba_i = proba[mask]
        n_i     = len(proba_i)
        mu_prob = proba_i.mean(axis=0)
        dists   = np.linalg.norm(proba_i - mu_prob, axis=1)
        m       = min(max(min_n, int(n_i * tail_ratio)), n_i)
        extreme = np.sort(dists)[-m:]
        kappa, _, lam = stats.weibull_min.fit(extreme, floc=0)
        params[i] = {
            "kappa": float(kappa), "lambda_": float(lam),
            "mu_raw": mu_prob.tolist(),   # 存到 mu_raw 字段（实际是 softmax 空间）
            "mu_prob": mu_prob.tolist(),
            "n_train": int(n_i), "n_tail": int(m),
        }
    return params


def predict_openmax_softmax(model, wp_softmax, X, batch_size=10000):
    """
    OpenMax 原版推理：距离在 softmax 空间，使用 survival function（原论文）。
    注意：这是故意保留原版错误，用于对照实验。
    """
    proba = model.predict_proba(X)
    n, N  = proba.shape
    scores = np.zeros((n, N + 1))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xp  = proba[start:end]
        order = np.argsort(-xp, axis=1)
        rank  = np.empty_like(order)
        rank[np.arange(end-start)[:, None], order] = np.arange(1, N+1)

        for i_key, p in wp_softmax.items():
            i    = int(i_key)
            mu   = np.array(p["mu_raw"])    # softmax 空间均值
            lam  = p["lambda_"]; kappa = p["kappa"]
            dist_i = np.linalg.norm(xp - mu, axis=1)    # softmax 空间距离
            exp_v  = np.clip((dist_i/lam)**kappa if lam > 0
                             else np.zeros(end-start), 0, 700)
            # 原版 survival function（不修复，保留原始方向错误）
            w_val  = np.exp(-exp_v)
            weight = (N - rank[:, i]) / N
            scores[start:end, i] += xp[:, i] * (1.0 - weight * w_val)
            scores[start:end, N] += xp[:, i] * weight * w_val

    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_s   = np.exp(np.clip(shifted, -500, 0))
    P_matrix = exp_s / exp_s.sum(axis=1, keepdims=True)
    return P_matrix


# ══════════════════════════════════════════════════════════════════════════
# 主运行函数
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 60)
    print("  Step 9.2  横向对比实验")
    print("═" * 60)

    # ── 加载公共资源 ──────────────────────────────────────────────────────
    feat_cols = load_features()
    model     = load_model("lgbm_final.pkl")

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

    # 读取最优 tail_ratio
    best_config_path = RESULT_DIR / "step9_best_config.json"
    if best_config_path.exists():
        with open(best_config_path) as f:
            cfg = json.load(f)
        best_tr = cfg.get("best_tail_ratio", 0.05)
        T_star  = cfg.get("T_star", 0.24)
    else:
        # 降级：使用步骤六默认值和步骤七 T*
        best_tr = 0.05
        with open(RESULT_DIR / "step7_threshold.json") as f:
            T_star = json.load(f).get("T_star", 0.24)
        print(f"  [WARN] step9_best_config.json 不存在，使用默认 tail_ratio={best_tr}")

    print(f"  最优 tail_ratio = {best_tr}  |  T* = {T_star}")

    # 各方法预计算的 softmax 概率（Test_A / Val_known 共用同一模型）
    proba_val_k  = model.predict_proba(X_val_k)
    proba_test_a = model.predict_proba(X_test_a)
    proba_test_b = model.predict_proba(X_test_b)

    all_results = []

    # ══════════════════════════════════════════════════════════════════════
    # ①  Closed-Set Only（LightGBM 封闭集）
    # ══════════════════════════════════════════════════════════════════════
    print("\n  ① Closed-Set Only ...")
    # 直接读步骤四基线结果
    with open(RESULT_DIR / "step4_baseline.json") as f:
        baseline = json.load(f)

    # 对 Test_B（Gear）：Gear 被判为「任意非 Normal 类」的比例
    udr_closed = 0.0  # 封闭集无 Unknown 输出，UDR 定义为 0

    # AUROC：用 1 - p_max（封闭集没有 P_unknown，用最大 softmax 补数作代理）
    pmax_a = proba_test_a.max(axis=1)
    pmax_b = proba_test_b.max(axis=1)
    score_closed_a = 1.0 - pmax_a
    score_closed_b = 1.0 - pmax_b

    scores_all_closed = np.concatenate([score_closed_a, score_closed_b])
    labels_all_closed = np.concatenate([np.zeros(len(score_closed_a)),
                                         np.ones(len(score_closed_b))])
    auroc_closed = float(roc_auc_score(labels_all_closed, scores_all_closed))

    closed_result = {
        "method": "Closed-Set Only",
        "T_star": None,
        "auroc": auroc_closed,
        "argmax_decision": {
            "Test_A_macro_f1": baseline["macro_f1"],
            "Test_A_per_class_f1": baseline["per_class_f1"],
            "Test_A_fpr": baseline["fpr_normal"],
        },
        "threshold_decision": {
            "Test_A_macro_f1": baseline["macro_f1"],
            "Test_A_fpr_to_unknown": 0.0,
            "Test_B_udr": 0.0,
            "note": "封闭集无 Unknown 输出，UDR=0",
        },
    }
    all_results.append(closed_result)
    print(f"    AUROC={auroc_closed:.4f}  UDR(非Normal)={udr_closed:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # ②  1 - p_max
    # ══════════════════════════════════════════════════════════════════════
    print("\n  ② 1-p_max ...")
    score_1pmax_val = 1.0 - proba_val_k.max(axis=1)
    score_1pmax_a   = score_closed_a          # 已计算
    score_1pmax_b   = score_closed_b

    T_1pmax = get_threshold_fpr(score_1pmax_val, y_val_k)
    res_1pmax = evaluate_on_test(y_test_a, score_1pmax_a, score_1pmax_b,
                                  proba_test_a, T_1pmax, "1-p_max")
    all_results.append(res_1pmax)
    print(f"    T*={T_1pmax:.3f}  AUROC={res_1pmax['auroc']:.4f}"
          f"  UDR={res_1pmax['threshold_decision']['Test_B_udr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # ③  Entropy
    # ══════════════════════════════════════════════════════════════════════
    print("\n  ③ Entropy ...")
    score_ent_val = entropy_unknown_score(model, X_val_k)
    score_ent_a   = entropy_unknown_score(model, X_test_a)
    score_ent_b   = entropy_unknown_score(model, X_test_b)

    T_ent = get_threshold_fpr(score_ent_val, y_val_k)
    res_ent = evaluate_on_test(y_test_a, score_ent_a, score_ent_b,
                                proba_test_a, T_ent, "Entropy")
    all_results.append(res_ent)
    print(f"    T*={T_ent:.3f}  AUROC={res_ent['auroc']:.4f}"
          f"  UDR={res_ent['threshold_decision']['Test_B_udr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # ④  OpenMax 原版（softmax 空间，故意保留原版缺陷作对照）
    # ══════════════════════════════════════════════════════════════════════
    print("\n  ④ OpenMax 原版（softmax 空间）...")
    wp_softmax = fit_weibull_softmax(model, X_train, y_train, tail_ratio=best_tr)

    # Val_known 上获取 P_unknown 用于定 T*
    P_val_sm    = predict_openmax_softmax(model, wp_softmax, X_val_k)
    score_sm_val = P_val_sm[:, N_KNOWN]

    P_a_sm      = predict_openmax_softmax(model, wp_softmax, X_test_a)
    P_b_sm      = predict_openmax_softmax(model, wp_softmax, X_test_b)
    score_sm_a  = P_a_sm[:, N_KNOWN]
    score_sm_b  = P_b_sm[:, N_KNOWN]

    T_sm = get_threshold_fpr(score_sm_val, y_val_k)
    res_sm = evaluate_on_test(y_test_a, score_sm_a, score_sm_b,
                               proba_test_a, T_sm, "OpenMax-Softmax")
    all_results.append(res_sm)
    print(f"    T*={T_sm:.3f}  AUROC={res_sm['auroc']:.4f}"
          f"  UDR={res_sm['threshold_decision']['Test_B_udr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # ⑤  本方法（EVT CDF + logit 空间，最优 tail_ratio）
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n  ⑤ 本方法（EVT CDF + logit，tail_ratio={best_tr}）...")
    wp_best = fit_weibull(model, X_train, y_train, tail_ratio=best_tr)

    _, P_val_evt = predict_open_set(model, wp_best, X_val_k)
    score_evt_val = P_val_evt[:, N_KNOWN]

    _, P_a_evt = predict_open_set(model, wp_best, X_test_a)
    _, P_b_evt = predict_open_set(model, wp_best, X_test_b)
    score_evt_a = P_a_evt[:, N_KNOWN]
    score_evt_b = P_b_evt[:, N_KNOWN]

    # 阈值：使用步骤七固定的 T*（与 FPR 约束法一致）
    T_evt = T_star
    res_evt = evaluate_on_test(y_test_a, score_evt_a, score_evt_b,
                                proba_test_a, T_evt, "EVT-CDF (ours)")
    all_results.append(res_evt)
    print(f"    T*={T_evt:.3f}  AUROC={res_evt['auroc']:.4f}"
          f"  UDR={res_evt['threshold_decision']['Test_B_udr']:.4f}")

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    with open(RESULT_DIR / "step9_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("\n  完整对比结果已保存：results/step9_comparison.json")

    # ── 打印汇总表 ────────────────────────────────────────────────────────
    print("\n  ┌────────────────────────────┬────────┬────────┬────────┬────────┐")
    print("  │ Method                     │ F1(A)  │ FPR(A) │ UDR(B) │  AUROC │")
    print("  ├────────────────────────────┼────────┼────────┼────────┼────────┤")
    for r in all_results:
        name  = r["method"][:28].ljust(28)
        f1    = r["argmax_decision"]["Test_A_macro_f1"]
        fpr   = r["argmax_decision"]["Test_A_fpr"]
        udr   = r["threshold_decision"]["Test_B_udr"]
        auroc = r["auroc"]
        print(f"  │ {name} │ {f1:.4f} │ {fpr:.4f} │ {udr:.4f} │ {auroc:.4f} │")
    print("  └────────────────────────────┴────────┴────────┴────────┴────────┘")

    # ══════════════════════════════════════════════════════════════════════
    # 可视化
    # ══════════════════════════════════════════════════════════════════════
    method_names = [r["method"] for r in all_results]
    udrs_list    = [r["threshold_decision"]["Test_B_udr"] for r in all_results]
    aurocs_list  = [r["auroc"] for r in all_results]

    colors = ["#94A3B8", "#60A5FA", "#34D399", "#FBBF24", "#EF4444"]
    # 最后一个（本方法）用醒目红色

    # ── UDR 对比条形图 ──
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(range(len(method_names)), udrs_list, color=colors, edgecolor="white",
                  linewidth=0.8)
    ax.set_xticks(range(len(method_names)))
    ax.set_xticklabels(
        ["①\nClosed-Set", "②\n1-p_max", "③\nEntropy",
         "④\nOpenMax\n(softmax)", "⑤\nEVT-CDF\n(ours)"],
        fontsize=10)
    ax.set_ylabel("UDR on Test_B (Gear)", fontsize=12)
    ax.set_ylim(0, min(1.0, max(udrs_list) * 1.25 + 0.05))
    ax.set_title("9.2  Unknown Detection Rate (UDR) Comparison", fontsize=13)
    for bar, val in zip(bars, udrs_list):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.05, linestyle="--", color="gray", alpha=0.5, linewidth=0.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_comparison_udr.png", dpi=150)
    plt.close()
    print("\n  图表已保存：figures/step9_comparison_udr.png")

    # ══════════════════════════════════════════════════════════════════════
    # 图 5.3.1 — 封闭集 vs 开放集 UDR 对比柱状图
    # 修正：DCNN 和 CANIntelliIDS 是封闭集深度学习方法，UDR 按定义为 0%。
    # 1-p_max 和 OpenMax 是 OSR 拒绝策略，应用在本研究的 LightGBM 上，
    # 它们的对比结果在 Fig. 5.3.2 / Fig. 5.3.2b 中呈现，不应混入本图。
    # ══════════════════════════════════════════════════════════════════════
    res_map = {r["method"]: r for r in all_results}

    # 四个方法 + 对应的 UDR/F1 数据来源
    # Closed-set 方法的 UDR 按定义为 0；F1 取自论文 Table 5.4 / step4_baseline.json
    closed_set_f1 = res_map["Closed-Set Only"]["argmax_decision"]["Test_A_macro_f1"]
    ours = res_map["EVT-CDF (ours)"]
    ours_udr = ours["threshold_decision"]["Test_B_udr"] * 100
    ours_f1 = ours["argmax_decision"]["Test_A_macro_f1"]

    methods_531 = [
        # (label, UDR%, F1, color, is_ours)
        ("LightGBM\n(closed-set,\nthis work)", 0.0, closed_set_f1, "#9CA3AF", False),
        ("DCNN\n[Song 2020]", 0.0, 0.99, "#9CA3AF", False),
        ("CANIntelliIDS\n[Javed 2021]", 0.0, 0.99, "#9CA3AF", False),
        ("EVT-CDF\n(Ours)", ours_udr, ours_f1, "#DC2626", True),
    ]
    # 注：DCNN/CANIntelliIDS 的 F1 来自原文献报告值（约 0.99）。如果论文中
    # 你引用的具体数值不同，可在此处替换为你 Table 5.4 中的实际值。

    labels_531 = [m[0] for m in methods_531]
    udrs_531 = [m[1] for m in methods_531]
    f1s_531 = [m[2] for m in methods_531]
    colors_531 = [m[3] for m in methods_531]

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    x = np.arange(len(labels_531))
    bars = ax.bar(x, udrs_531, color=colors_531, edgecolor="white",
                  linewidth=1.0, width=0.6)

    y_max = max(max(udrs_531) * 1.30, 12.0)

    # 柱顶：UDR
    for bar, udr_v in zip(bars, udrs_531):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_max * 0.025,
                f"UDR={udr_v:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    # F1 标注：高柱写柱内白字、矮柱（0%）写柱顶上方深色
    for bar, f1_v in zip(bars, f1s_531):
        h = bar.get_height()
        if h >= y_max * 0.10:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h * 0.06,
                    f"F1≈{f1_v:.3f}" if f1_v < 0.995 else f"F1={f1_v:.3f}",
                    ha="center", va="bottom",
                    fontsize=9.5, color="white", fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    y_max * 0.10,
                    f"F1≈{f1_v:.3f}" if f1_v < 0.995 else f"F1={f1_v:.3f}",
                    ha="center", va="bottom",
                    fontsize=9.5, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_531, fontsize=10)
    ax.set_ylabel("UDR on Test_B / Gear (%)", fontsize=12)
    ax.set_ylim(0, y_max)
    ax.set_title("Fig. 5.3.1  Closed-Set vs Open-Set UDR Comparison\n"
                 "(Macro F1 shown inside each bar)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#9CA3AF",
              label="Closed-set methods (UDR ≡ 0% by definition)"),
        Patch(facecolor="#DC2626", label="Open-set (Ours)"),
    ]
    ax.legend(handles=legend_elems, loc="upper left", fontsize=9.5, frameon=False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_5_3_1_closed_vs_open_udr.png",
                dpi=200, bbox_inches="tight")
    plt.close()
    print("  图表已保存：figures/fig_5_3_1_closed_vs_open_udr.png")

    # ══════════════════════════════════════════════════════════════════════
    # 图 5.3.2 — 4 种 OSR 方法的 ROC 曲线对比（FPR=5% 操作约束线）
    # 省略 Closed-Set（其 score 与 1-p_max 完全相同，画出会重合）
    # ══════════════════════════════════════════════════════════════════════
    from sklearn.metrics import roc_curve

    method_scores = {
        "1-p_max": (score_1pmax_a, score_1pmax_b, "#3B82F6", "-"),
        "Entropy": (score_ent_a, score_ent_b, "#10B981", "-"),
        "OpenMax-Softmax": (score_sm_a, score_sm_b, "#F59E0B", "-"),
        "EVT-CDF (ours)": (score_evt_a, score_evt_b, "#DC2626", "-"),
    }

    # 手动微调每个 marker 的标注位置（避免重叠）
    annot_offset = {
        "1-p_max": (12, 10),
        "Entropy": (12, -2),
        "OpenMax-Softmax": (12, 0),
        "EVT-CDF (ours)": (12, 18),
    }

    fig, ax = plt.subplots(figsize=(7.8, 6.2))

    for name, (s_a, s_b, color, ls) in method_scores.items():
        scores_all = np.concatenate([s_a, s_b])
        labels_all = np.concatenate([np.zeros(len(s_a)), np.ones(len(s_b))])
        fpr, tpr, _ = roc_curve(labels_all, scores_all)
        auc_v = float(roc_auc_score(labels_all, scores_all))

        lw = 2.8 if name == "EVT-CDF (ours)" else 1.6
        z = 4 if name == "EVT-CDF (ours)" else 2
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw,
                label=f"{name}  (AUROC={auc_v:.3f})", zorder=z)

        # FPR=5% 处的 TPR
        idx_5 = np.argmin(np.abs(fpr - TARGET_FPR))
        tpr_at_5 = tpr[idx_5]
        ax.plot(fpr[idx_5], tpr_at_5, marker="o", markersize=9,
                color=color, markeredgecolor="black", markeredgewidth=1.0,
                zorder=6)

        dx, dy = annot_offset[name]
        ax.annotate(f"{tpr_at_5 * 100:.1f}%",
                    xy=(fpr[idx_5], tpr_at_5),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=10.5, color=color,
                    fontweight="bold" if name == "EVT-CDF (ours)" else "normal")

    # FPR=5% 操作约束线
    ax.axvline(TARGET_FPR, color="black", linestyle=":", linewidth=1.3, alpha=0.7)
    ax.text(TARGET_FPR + 0.012, 0.72,
            "Operating\nConstraint\n(FPR ≤ 5%)",
            fontsize=9.5, color="black", alpha=0.8)

    # 对角线
    ax.plot([0, 1], [0, 1], color="gray", linestyle="-.", alpha=0.4, linewidth=1)

    ax.set_xlim(-0.005, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR / UDR)", fontsize=12)
    ax.set_title("Fig. 5.3.2  ROC Curves of Four Open-Set Methods\n"
                 "Marker = UDR at FPR = 5%  (Operating Constraint)", fontsize=12)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_5_3_2_roc_comparison.png",
                dpi=200, bbox_inches="tight")
    plt.close()
    print("  图表已保存：figures/fig_5_3_2_roc_comparison.png")

    # ── AUROC 对比条形图 ──
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(range(len(method_names)), aurocs_list, color=colors,
                  edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(method_names)))
    ax.set_xticklabels(
        ["①\nClosed-Set", "②\n1-p_max", "③\nEntropy",
         "④\nOpenMax\n(softmax)", "⑤\nEVT-CDF\n(ours)"],
        fontsize=10)
    ax.set_ylabel("AUROC (Gear vs Known)", fontsize=12)
    ax.set_ylim(0, min(1.0, max(aurocs_list) * 1.15 + 0.05))
    ax.set_title("9.2  AUROC Comparison", fontsize=13)
    for bar, val in zip(bars, aurocs_list):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5,
               linewidth=0.8, label="Random baseline")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_comparison_auroc.png", dpi=150)
    plt.close()
    print("  图表已保存：figures/step9_comparison_auroc.png")

    print("\n═" * 30)
    print("  9.2 横向对比完成")
    print("═" * 30)


if __name__ == "__main__":
    main()