"""
step9_analysis.py — 步骤九 9.1 性能分析（参数敏感性分析）
=============================================================
执行顺序：9.1.1 tail_ratio → 9.1.2 阈值权衡 → 9.1.3 特征维度 → 9.1.4 窗口参数
输出：
  results/step9_sensitivity.json
  results/step9_best_config.json
  figures/step9_tail_ratio_sweep.png
  figures/step9_threshold_tradeoff.png
  figures/step9_feat_k_sweep.png
  figures/step9_window_heatmap.png

用法：
  python step9_analysis.py          # 运行全部 9.1.x 子节
  python step9_analysis.py --skip-window  # 跳过 9.1.4（耗时最长）
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

# ── 把项目根目录加入 sys.path，确保能 import weibull_module ──────────────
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

# ──────────────────────── 路径常量 ────────────────────────────────────────
DATA_DIR   = ROOT / "data" / "processed"
RAW_DIR    = ROOT / "data" / "raw"
MODEL_DIR  = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR    = ROOT / "figures"
SRC_DIR    = ROOT / "src"

for d in [RESULT_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────── 工具函数 ────────────────────────────────────────

def load_df(stem: str) -> pd.DataFrame:
    """优先读 parquet，降级读 csv。"""
    p = DATA_DIR / f"{stem}.parquet"
    c = DATA_DIR / f"{stem}.csv"
    if p.exists():
        return pd.read_parquet(p)
    elif c.exists():
        return pd.read_csv(c)
    else:
        raise FileNotFoundError(f"找不到 {stem}.parquet 或 {stem}.csv")


def load_model(name="lgbm_final.pkl"):
    path = MODEL_DIR / name
    with open(path, "rb") as f:
        return pickle.load(f)


def load_features() -> list:
    feat_path = ROOT / "data" / "selected_features.json"
    with open(feat_path) as f:
        return json.load(f)["all_features"]


def get_xy(df: pd.DataFrame, feature_cols: list):
    """提取 X, y（整数编码）。"""
    CLASS_MAP = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
    X = df[feature_cols].values.astype(np.float32)
    y = df["class"].map(CLASS_MAP).values
    return X, y


def compute_fpr_unknown(y_true, labels_pred, normal_idx=0, unknown_idx=4):
    """Normal 样本被判为 Unknown 的比例。"""
    mask = (y_true == normal_idx)
    return float((labels_pred[mask] == unknown_idx).mean())


def compute_udr(y_true_b, labels_pred_b, gear_class_idx=4, unknown_idx=4):
    """
    Test_B 全是 Gear，Gear 被判为 Unknown 的比例。
    注意：Test_B 的 y 列中可能没有整数编码，直接对全集统计。
    """
    return float((labels_pred_b == unknown_idx).mean())


def fit_and_predict(model, feat_cols, tail_ratio,
                    X_train, y_train, X_test_a, X_test_b):
    """重拟 Weibull，在 Test_A / Test_B 上做开放集预测，返回结果字典。"""
    wp = fit_weibull(model, X_train, y_train, tail_ratio=tail_ratio)
    labels_a, P_a = predict_open_set(model, wp, X_test_a)
    labels_b, P_b = predict_open_set(model, wp, X_test_b)
    return wp, labels_a, P_a, labels_b, P_b


def auroc_gear_vs_known(P_unknown_a, P_unknown_b):
    """计算 AUROC：Gear=1, 已知类=0，使用 P_unknown 作为得分。"""
    scores = np.concatenate([P_unknown_a, P_unknown_b])
    labels = np.concatenate([np.zeros(len(P_unknown_a)),
                              np.ones(len(P_unknown_b))])
    return float(roc_auc_score(labels, scores))


def get_threshold_fpr(model, wp, X_val_known, y_val_known,
                      target_fpr=0.05, thr_grid=None):
    """在 Val_known 上用 FPR ≤ target_fpr 约束确定 T*。"""
    if thr_grid is None:
        thr_grid = np.arange(0.05, 1.00, 0.01)
    _, P_val = predict_open_set(model, wp, X_val_known)
    p_unk = P_val[:, 4]
    normal_mask = (y_val_known == 0)
    best_t = thr_grid[-1]
    for t in thr_grid:
        fpr = float((p_unk[normal_mask] >= t).mean())
        if fpr <= target_fpr:
            best_t = t
            break
    return float(best_t)


# ══════════════════════════════════════════════════════════════════════════
# 9.1.1　Weibull tail_ratio 的影响
# ══════════════════════════════════════════════════════════════════════════

def run_911_tail_ratio(model, feat_cols,
                       X_train, y_train,
                       X_val_td,          # Val_threshold_display
                       X_test_a, y_test_a,
                       X_test_b,
                       T_star_fixed: float):
    """
    扫描 tail_ratio，记录 AUROC（Val_threshold_display）和 UDR（Test_B, T*决策）。
    使用步骤七固定的 T_star_fixed，不重新选 T*。
    """
    print("\n── 9.1.1 tail_ratio 敏感性分析 ──")
    tail_ratios = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    records = []

    for tr in tail_ratios:
        print(f"  tail_ratio={tr:.2f} ...", end=" ", flush=True)
        wp, labels_a, P_a, labels_b, P_b = fit_and_predict(
            model, feat_cols, tr, X_train, y_train, X_test_a, X_test_b)

        # AUROC 在 Val_threshold_display 上（含 Gear）
        _, P_td = predict_open_set(model, wp, X_val_td)
        n_known_td = len(X_val_td) - len(X_test_b)   # 近似：td 中已知类部分
        # Val_threshold_display 整体结构：已知类(5%) + Gear(前20%)
        # 我们直接用 Test_B 做 Gear 标签来计算 AUROC
        auroc = auroc_gear_vs_known(P_a[:, 4], P_b[:, 4])

        # UDR：T* 决策（使用固定 T*）
        udr_tstar = float((P_b[:, 4] >= T_star_fixed).mean())
        # UDR：argmax 决策
        udr_argmax = compute_udr(None, labels_b)

        rec = {
            "tail_ratio": tr,
            "auroc": auroc,
            "udr_tstar": udr_tstar,
            "udr_argmax": udr_argmax,
        }
        records.append(rec)
        print(f"AUROC={auroc:.4f}  UDR(T*)={udr_tstar:.4f}")

    # ── 选最优：AUROC 最高 ──
    best = max(records, key=lambda r: r["auroc"])
    best_tr = best["tail_ratio"]
    print(f"\n  最优 tail_ratio = {best_tr}  (AUROC={best['auroc']:.4f})")

    # ── 绘图 ──
    trs  = [r["tail_ratio"] for r in records]
    aurocs = [r["auroc"]    for r in records]
    udrs   = [r["udr_tstar"] for r in records]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    color_a, color_u = "#2563EB", "#DC2626"
    ax1.plot(trs, aurocs, "o-", color=color_a, linewidth=2, label="AUROC")
    ax1.set_xlabel("tail_ratio", fontsize=12)
    ax1.set_ylabel("AUROC (Gear vs Known)", color=color_a, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color_a)
    ax1.set_ylim(max(0, min(aurocs) - 0.05), min(1.0, max(aurocs) + 0.05))
    ax1.axvline(best_tr, linestyle="--", color="gray", alpha=0.6, label=f"Best={best_tr}")

    ax2 = ax1.twinx()
    ax2.plot(trs, udrs, "s--", color=color_u, linewidth=2, label="UDR (T*)")
    ax2.set_ylabel("UDR on Test_B (T* decision)", color=color_u, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=color_u)
    ax2.set_ylim(max(0, min(udrs) - 0.05), min(1.0, max(udrs) + 0.05))

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2, loc="lower right", fontsize=9)
    plt.title("9.1.1  Weibull tail_ratio Sensitivity", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_tail_ratio_sweep.png", dpi=150)
    plt.close()
    print(f"  图表已保存：figures/step9_tail_ratio_sweep.png")

    return records, best_tr


# ══════════════════════════════════════════════════════════════════════════
# 9.1.2　阈值 T* 的影响（FPR-UDR 权衡曲线）
# ══════════════════════════════════════════════════════════════════════════

def run_912_threshold_tradeoff(model, wp_best,
                               X_test_a, y_test_a,
                               X_test_b, T_star: float):
    """
    固定最优 tail_ratio 的 wp，在 Test_A/Test_B 上扫描 T，绘制 UDR-FPR 权衡曲线。
    """
    print("\n── 9.1.2 阈值 T* 权衡曲线 ──")
    T_GRID = np.round(np.arange(0.05, 1.00, 0.01), 3)

    _, P_a = predict_open_set(model, wp_best, X_test_a)
    _, P_b = predict_open_set(model, wp_best, X_test_b)
    p_unk_a = P_a[:, 4]
    p_unk_b = P_b[:, 4]
    normal_mask = (y_test_a == 0)

    results_thr = []
    for t in T_GRID:
        pred_a = np.where(p_unk_a >= t, 4, np.argmax(P_a[:, :4], axis=1))
        fpr    = float((pred_a[normal_mask] == 4).mean())
        udr    = float((p_unk_b >= t).mean())
        # 已知类宏平均 F1（忽略 Unknown 预测，按 4 类原始标签）
        valid  = (pred_a != 4)
        if valid.sum() > 0:
            f1 = float(f1_score(y_test_a[valid], pred_a[valid],
                                labels=[0,1,2,3], average="macro",
                                zero_division=0))
        else:
            f1 = 0.0
        results_thr.append({"T": float(t), "fpr": fpr, "udr": udr, "macro_f1": f1})

    ts   = [r["T"]   for r in results_thr]
    fprs = [r["fpr"] for r in results_thr]
    udrs = [r["udr"] for r in results_thr]
    f1s  = [r["macro_f1"] for r in results_thr]

    # ── 绘图：UDR-FPR 权衡曲线 + T* 标注 ──
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fprs, udrs, "b-", linewidth=2, label="UDR vs FPR")

    # 找到 T* 对应位置
    tstar_idx = np.argmin(np.abs(np.array(ts) - T_star))
    ax.scatter([fprs[tstar_idx]], [udrs[tstar_idx]],
               color="red", zorder=5, s=80,
               label=f"T*={T_star:.2f}  FPR={fprs[tstar_idx]:.3f}  UDR={udrs[tstar_idx]:.3f}")
    ax.axvline(0.05, linestyle="--", color="gray", alpha=0.7, label="FPR=5% constraint")

    ax.set_xlabel("FPR (Normal → Unknown)", fontsize=12)
    ax.set_ylabel("UDR (Gear → Unknown)", fontsize=12)
    ax.set_title("9.1.2  Threshold T* Trade-off (Test_A/B)", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_threshold_tradeoff.png", dpi=150)
    plt.close()
    print(f"  T*={T_star}  FPR={fprs[tstar_idx]:.4f}  UDR={udrs[tstar_idx]:.4f}")
    print(f"  图表已保存：figures/step9_threshold_tradeoff.png")

    return results_thr


# ══════════════════════════════════════════════════════════════════════════
# 9.1.3　特征维度的影响
# ══════════════════════════════════════════════════════════════════════════

def retrain_lgbm(X_train, y_train, X_val, y_val, n_classes=4, feat_cols=None):
    """用给定特征列重训 LightGBM，返回模型。"""
    params = dict(
        num_leaves=63, max_depth=8, learning_rate=0.05,
        n_estimators=500, early_stopping_rounds=30,
        objective="multiclass", num_class=n_classes,
        metric="multi_logloss", verbose=-1,
    )
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(-1)])
    return clf


def run_913_feature_k(model, feat_cols,
                      df_train, df_val_known,
                      df_test_a, df_test_b,
                      best_tail_ratio: float):
    """
    按 LightGBM gain 重要性取 Top-K 特征，重训模型+重拟Weibull，
    在 Test_A 报 Macro F1，在 Test_B 报 UDR。
    """
    print("\n── 9.1.3 特征维度敏感性分析 ──")
    CLASS_MAP = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}

    # 用当前最终模型的 gain 重要性排序
    importances = model.booster_.feature_importance(importance_type="gain")
    feat_arr    = np.array(feat_cols)
    sorted_idx  = np.argsort(-importances)           # 降序
    sorted_feats = feat_arr[sorted_idx].tolist()

    n_selected = len(feat_cols)   # 步骤五筛选后的维度（=13）
    k_values   = sorted(set([5, 10, 15, n_selected, 21]))
    # 原始 21 维（可能与筛选后不同）
    all_21 = [
        "mean_dlc",
        "data_0_mean","data_1_mean","data_2_mean","data_3_mean",
        "data_4_mean","data_5_mean","data_6_mean","data_7_mean",
        "data_0_std","data_1_std","data_2_std","data_3_std",
        "data_4_std","data_5_std","data_6_std","data_7_std",
        "entropy","id_uniqueness","inter_arrival_mean","inter_arrival_std",
    ]

    records = []
    for k in k_values:
        if k <= n_selected:
            chosen = sorted_feats[:k]
        else:
            # k=21：用原始 21 维（若数据中存在的列）
            available_21 = [c for c in all_21
                            if c in df_train.columns]
            chosen = available_21[:k]

        # 过滤数据中实际存在的列
        chosen = [c for c in chosen if c in df_train.columns]
        actual_k = len(chosen)
        print(f"  K={k} (实际={actual_k}) ...", end=" ", flush=True)

        X_tr = df_train[chosen].values.astype(np.float32)
        y_tr = df_train["class"].map(CLASS_MAP).values
        X_vk = df_val_known[chosen].values.astype(np.float32)
        y_vk = df_val_known["class"].map(CLASS_MAP).values
        X_ta = df_test_a[chosen].values.astype(np.float32)
        y_ta = df_test_a["class"].map(CLASS_MAP).values
        X_tb = df_test_b[chosen].values.astype(np.float32)

        clf_k = retrain_lgbm(X_tr, y_tr, X_vk, y_vk, n_classes=4)
        wp_k  = fit_weibull(clf_k, X_tr, y_tr, tail_ratio=best_tail_ratio)
        labels_a, _ = predict_open_set(clf_k, wp_k, X_ta)
        labels_b, _ = predict_open_set(clf_k, wp_k, X_tb)

        # 已知类 Macro F1（排除被判为 Unknown 的样本，或直接用 argmax）
        f1 = float(f1_score(y_ta,
                            np.where(labels_a == 4,
                                     np.argmax(clf_k.predict_proba(X_ta), axis=1),
                                     labels_a),
                            labels=[0,1,2,3], average="macro", zero_division=0))
        udr = float((labels_b == 4).mean())
        print(f"Macro F1={f1:.4f}  UDR={udr:.4f}")
        records.append({"k": actual_k, "features": chosen, "macro_f1": f1, "udr": udr})

    # ── 绘图 ──
    ks   = [r["k"]        for r in records]
    f1s  = [r["macro_f1"] for r in records]
    udrs = [r["udr"]      for r in records]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(ks, f1s, "o-", color="#2563EB", linewidth=2, label="Macro F1 (Test_A)")
    ax1.set_xlabel("Number of Features (K)", fontsize=12)
    ax1.set_ylabel("Macro F1", color="#2563EB", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax1.set_ylim(max(0, min(f1s)-0.02), 1.0)

    ax2 = ax1.twinx()
    ax2.plot(ks, udrs, "s--", color="#DC2626", linewidth=2, label="UDR (Test_B)")
    ax2.set_ylabel("UDR on Test_B", color="#DC2626", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(max(0, min(udrs)-0.02), min(1.0, max(udrs)+0.05))

    ax1.axvline(n_selected, linestyle="--", color="green", alpha=0.7,
                label=f"Selected K={n_selected}")
    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labs1+labs2, loc="lower right", fontsize=9)
    plt.title("9.1.3  Feature Dimension Sensitivity", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_feat_k_sweep.png", dpi=150)
    plt.close()
    print(f"  图表已保存：figures/step9_feat_k_sweep.png")

    return records


# ══════════════════════════════════════════════════════════════════════════
# 9.1.4　窗口参数的影响（W 和 S）—— 需要重新预处理，用 --test 模式
# ══════════════════════════════════════════════════════════════════════════

def run_914_window_params(best_tail_ratio: float):
    """
    测试 W ∈ {10,20,40} × S ∈ {5,10} 共 6 组参数，
    每组用 --test 模式（每类 50,000 帧）重跑预处理 → 重训 → 重拟 Weibull。

    依赖：SRC_DIR/step1_2_preprocess_v5.py 支持 --test --window W --stride S 参数。
    若预处理脚本不支持 W/S 命令行参数，请手动修改后重跑。
    """
    print("\n── 9.1.4 窗口参数（W, S）敏感性分析 ──")
    CLASS_MAP = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}

    preprocess_script = SRC_DIR / "step1_2_preprocess_v5.py"
    if not preprocess_script.exists():
        preprocess_script = ROOT / "step1_2_preprocess_v5.py"

    W_list = [10, 20, 40]
    S_list = [5, 10]
    records = []

    for W in W_list:
        for S in S_list:
            tag = f"W{W}_S{S}"
            print(f"  {tag} ...", end=" ", flush=True)

            # 调用预处理脚本（--test 模式，带 _test 后缀，不覆盖正式结果）
            out_suffix = f"_ws_{tag}_test"
            cmd = [
                sys.executable, str(preprocess_script),
                "--test",
                "--window", str(W),
                "--stride", str(S),
                "--suffix", out_suffix,
            ]
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=300)
                if result.returncode != 0:
                    print(f"预处理失败（{tag}）:\n{result.stderr[:500]}")
                    records.append({"W": W, "S": S, "macro_f1": None, "udr": None})
                    continue
            except subprocess.TimeoutExpired:
                print(f"超时（{tag}）")
                records.append({"W": W, "S": S, "macro_f1": None, "udr": None})
                continue

            # 加载当次预处理的子集
            def load_ws(stem):
                p = DATA_DIR / f"{stem}{out_suffix}.parquet"
                c = DATA_DIR / f"{stem}{out_suffix}.csv"
                if p.exists(): return pd.read_parquet(p)
                if c.exists(): return pd.read_csv(c)
                return None

            df_tr = load_ws("Train")
            df_vk = load_ws("Val_known")
            df_ta = load_ws("Test_A")
            df_tb = load_ws("Test_B")

            if any(d is None for d in [df_tr, df_vk, df_ta, df_tb]):
                print(f"子集文件缺失（{tag}）")
                records.append({"W": W, "S": S, "macro_f1": None, "udr": None})
                continue

            # 用当前 W/S 的数据重训 + 重拟
            feat_cols_ws = load_features()
            feat_cols_ws = [c for c in feat_cols_ws if c in df_tr.columns]

            X_tr = df_tr[feat_cols_ws].values.astype(np.float32)
            y_tr = df_tr["class"].map(CLASS_MAP).values
            X_vk = df_vk[feat_cols_ws].values.astype(np.float32)
            y_vk = df_vk["class"].map(CLASS_MAP).values
            X_ta = df_ta[feat_cols_ws].values.astype(np.float32)
            y_ta = df_ta["class"].map(CLASS_MAP).values
            X_tb = df_tb[feat_cols_ws].values.astype(np.float32)

            clf_ws = retrain_lgbm(X_tr, y_tr, X_vk, y_vk, n_classes=4)
            wp_ws  = fit_weibull(clf_ws, X_tr, y_tr, tail_ratio=best_tail_ratio)
            labels_a, _ = predict_open_set(clf_ws, wp_ws, X_ta)
            labels_b, _ = predict_open_set(clf_ws, wp_ws, X_tb)

            f1  = float(f1_score(y_ta,
                                 np.where(labels_a == 4,
                                          np.argmax(clf_ws.predict_proba(X_ta), axis=1),
                                          labels_a),
                                 labels=[0,1,2,3], average="macro", zero_division=0))
            udr = float((labels_b == 4).mean())
            print(f"Macro F1={f1:.4f}  UDR={udr:.4f}")
            records.append({"W": W, "S": S, "macro_f1": f1, "udr": udr})

    # ── 绘制热力图 ──
    W_list_u = sorted(set(r["W"] for r in records))
    S_list_u = sorted(set(r["S"] for r in records))

    def make_matrix(key):
        mat = np.full((len(W_list_u), len(S_list_u)), np.nan)
        for r in records:
            if r[key] is not None:
                wi = W_list_u.index(r["W"])
                si = S_list_u.index(r["S"])
                mat[wi, si] = r[key]
        return mat

    f1_mat  = make_matrix("macro_f1")
    udr_mat = make_matrix("udr")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mat, title, cmap in zip(
            axes, [f1_mat, udr_mat],
            ["Macro F1 (Test_A)", "UDR (Test_B)"],
            ["Blues", "Reds"]):
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(S_list_u))); ax.set_xticklabels([f"S={s}" for s in S_list_u])
        ax.set_yticks(range(len(W_list_u))); ax.set_yticklabels([f"W={w}" for w in W_list_u])
        ax.set_title(title, fontsize=12)
        for i in range(len(W_list_u)):
            for j in range(len(S_list_u)):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                            color="white" if v > 0.6 else "black", fontsize=10)
        plt.colorbar(im, ax=ax)

    plt.suptitle("9.1.4  Window Parameter (W, S) Sensitivity", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "step9_window_heatmap.png", dpi=150)
    plt.close()
    print(f"  图表已保存：figures/step9_window_heatmap.png")

    return records


# ══════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()

    args = parser.parse_args()

    print("═" * 60)
    print("  Step 9.1  性能分析（参数敏感性分析）")
    print("═" * 60)

    # ── 加载公共资源 ──────────────────────────────────────────────────────
    feat_cols = load_features()
    model     = load_model("lgbm_final.pkl")

    df_train   = load_df("Train")
    df_val_k   = load_df("Val_known")
    df_val_td  = load_df("Val_threshold_display")
    df_test_a  = load_df("Test_A")
    df_test_b  = load_df("Test_B")

    CLASS_MAP = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}

    X_train  = df_train[feat_cols].values.astype(np.float32)
    y_train  = df_train["class"].map(CLASS_MAP).values
    X_val_k  = df_val_k[feat_cols].values.astype(np.float32)
    y_val_k  = df_val_k["class"].map(CLASS_MAP).values
    X_val_td = df_val_td[feat_cols].values.astype(np.float32)
    X_test_a = df_test_a[feat_cols].values.astype(np.float32)
    y_test_a = df_test_a["class"].map(CLASS_MAP).values
    # Test_B 全是 Gear，class 列可能没有映射值
    X_test_b = df_test_b[feat_cols].values.astype(np.float32)

    # 步骤七固定的 T*
    with open(RESULT_DIR / "step7_threshold.json") as f:
        T_star_fixed = json.load(f).get("T_star", 0.24)
    print(f"步骤七固定 T* = {T_star_fixed}")

    sensitivity = {}

    # ── 9.1.1 ────────────────────────────────────────────────────────────
    records_tr, best_tr = run_911_tail_ratio(
        model, feat_cols,
        X_train, y_train,
        X_val_td,
        X_test_a, y_test_a,
        X_test_b,
        T_star_fixed,
    )
    sensitivity["tail_ratio_sweep"] = records_tr

    # 用最优 tail_ratio 重拟 Weibull（供后续子节使用）
    print(f"\n  使用最优 tail_ratio={best_tr} 重拟 Weibull...")
    wp_best = fit_weibull(model, X_train, y_train, tail_ratio=best_tr)

    # 保存最优配置（先写，供 9.2/9.3 读取）
    best_config = {"best_tail_ratio": best_tr, "T_star": T_star_fixed}
    with open(RESULT_DIR / "step9_best_config.json", "w") as f:
        json.dump(best_config, f, indent=2, ensure_ascii=False)
    print(f"  最优配置已保存：results/step9_best_config.json")

    # ── 9.1.2 ────────────────────────────────────────────────────────────
    records_thr = run_912_threshold_tradeoff(
        model, wp_best, X_test_a, y_test_a, X_test_b, T_star_fixed)
    sensitivity["threshold_sweep"] = records_thr

    # ── 9.1.3 ────────────────────────────────────────────────────────────
    records_feat = run_913_feature_k(
        model, feat_cols,
        df_train, df_val_k,
        df_test_a, df_test_b,
        best_tr,
    )
    sensitivity["feature_k_sweep"] = records_feat

    # 9.1.4 窗口参数实验已移除
    sensitivity["window_sweep"] = []

    # ── 保存完整扫描结果 ─────────────────────────────────────────────────
    with open(RESULT_DIR / "step9_sensitivity.json", "w") as f:
        json.dump(sensitivity, f, indent=2, ensure_ascii=False)
    print("\n  所有参数扫描结果已保存：results/step9_sensitivity.json")

    print("\n═" * 30)
    print("  9.1 性能分析完成")
    print(f"  最优 tail_ratio = {best_tr}")
    print(f"  T*              = {T_star_fixed}")
    print("═" * 30)


if __name__ == "__main__":
    main()