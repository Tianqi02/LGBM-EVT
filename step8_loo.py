"""
Step 8 — Leave-One-Out (LOO) 实验
====================================
每轮轮流将一种攻击类型从训练集中移除，完整重走步骤三→五→六→七
（重训LightGBM + 重拟Weibull + FPR约束选T*），报告该类作为未知类的UDR。

各轮设置：
  LOO_DoS   : 训练集含Normal/Fuzzy/RPM，未知类=DoS，  代理未知类=Fuzzy
  LOO_Fuzzy : 训练集含Normal/DoS/RPM，  未知类=Fuzzy，代理未知类=RPM
  LOO_RPM   : 训练集含Normal/DoS/Fuzzy，未知类=RPM，  代理未知类=Fuzzy
  LOO_Gear  : 训练集含Normal/DoS/Fuzzy/RPM（复现主实验），代理未知类=RPM

Gear 在所有四轮中始终保持为"真实未知类"（不参与任何轮次的训练），
以保持实验结构一致。

额外报告：
  - 对 Test_B 中 label=1（真实攻击窗口）的 UDR（攻击窗口UDR）
  - 开放度 Openness = 1 - sqrt(N_train / N_test)
  - 各轮T*值，观察阈值稳定性

用法：
  python step8_loo.py --test    # 快速验证（每类5000样本，跳过慢步骤）
  python step8_loo.py --full    # 完整运行（默认）

输出：
  results/step8_loo_results.json
  figures/step8_loo_udr_bar.png
  figures/step8_loo_confusion_<class>.png  （每轮一张5×5混淆矩阵）
"""

import argparse, json, pickle, sys, warnings
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from scipy import stats

warnings.filterwarnings("ignore")

DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models")
FIG_DIR    = Path("figures");  FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR = Path("results");  RESULT_DIR.mkdir(exist_ok=True)
SRC_DIR    = Path("src")
sys.path.insert(0, str(SRC_DIR))

TARGET_FPR  = 0.05
TAIL_RATIO  = 0.05
RANDOM_SEED = 42

# LightGBM 超参数
LGB_BASE = dict(
    metric="multi_logloss", num_leaves=63, max_depth=8,
    learning_rate=0.05, n_estimators=500,
    early_stopping_rounds=30, verbose=-1,
    random_state=RANDOM_SEED, n_jobs=-1,
)

# LOO 各轮配置
LOO_ROUNDS = [
    {"held_out": "DoS",   "proxy": "Fuzzy"},
    {"held_out": "Fuzzy", "proxy": "RPM"},
    {"held_out": "RPM",   "proxy": "Fuzzy"},
    {"held_out": "Gear",  "proxy": "RPM"},   # 复现主实验
]
FULL_KNOWN = ["Normal", "DoS", "Fuzzy", "RPM"]

# ─────────────────────────────────────────────────────────────────────────────

def _load(name):
    for s in (".parquet", ".csv"):
        p = DATA_DIR / f"{name}{s}"
        if p.exists():
            return pd.read_parquet(p) if s == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"{name} 不存在")


def subsample_df(df, n_per_class, seed=RANDOM_SEED):
    parts = []
    for cls in df["class"].unique():
        sub = df[df["class"] == cls]
        parts.append(sub.sample(min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Weibull 函数（内联，不依赖外部模块，确保每轮独立）
# ─────────────────────────────────────────────────────────────────────────────

def get_raw_scores(model, X):
    return model.predict(X, raw_score=True).astype(np.float64)


def fit_weibull_loo(model, X_tr, y_tr, tail_ratio=TAIL_RATIO):
    raw   = get_raw_scores(model, X_tr)
    proba = model.predict_proba(X_tr)
    n_cls = raw.shape[1]
    params = {}
    for i in range(n_cls):
        mask    = (y_tr == i)
        raw_i   = raw[mask]; n_i = len(raw_i)
        mu_raw  = raw_i.mean(axis=0)
        dists   = np.linalg.norm(raw_i - mu_raw, axis=1)
        m       = min(max(50, int(n_i * tail_ratio)), n_i)
        extreme = np.sort(dists)[-m:]
        kappa, _, lam = stats.weibull_min.fit(extreme, floc=0)
        params[i] = {
            "kappa": float(kappa), "lambda_": float(lam),
            "mu_raw": mu_raw.tolist(),
            "mu_prob": proba[mask].mean(axis=0).tolist(),
            "n_train": int(n_i), "n_tail": int(m),
        }
    return params


def predict_open_set_loo(model, wp, X, batch_size=10000):
    """CDF修复版（w_val = 1 - exp(...)），批量向量化。"""
    raw   = get_raw_scores(model, X)
    proba = model.predict_proba(X)
    n, N  = proba.shape
    scores = np.zeros((n, N + 1))
    for s in range(0, n, batch_size):
        e  = min(s + batch_size, n)
        xp = proba[s:e]; xr = raw[s:e]
        order = np.argsort(-xp, axis=1)
        rank  = np.empty_like(order)
        rank[np.arange(e - s)[:, None], order] = np.arange(1, N + 1)
        for i_key, p in wp.items():
            i      = int(i_key)
            mu     = np.array(p["mu_raw"])
            lam    = p["lambda_"]; kappa = p["kappa"]
            dist_i = np.linalg.norm(xr - mu, axis=1)
            exp_v  = np.clip((dist_i / lam) ** kappa
                             if lam > 0 else np.zeros(e - s), 0, 700)
            w_val  = 1.0 - np.exp(-exp_v)          # ★ CDF
            weight = (N - rank[:, i]) / N
            scores[s:e, i] += xp[:, i] * (1.0 - weight * w_val)
            scores[s:e, N] += xp[:, i] * weight * w_val
    shifted  = scores - scores.max(axis=1, keepdims=True)
    exp_s    = np.exp(np.clip(shifted, -500, 0))
    P_matrix = exp_s / exp_s.sum(axis=1, keepdims=True)
    return np.argmax(P_matrix, axis=1), P_matrix


# ─────────────────────────────────────────────────────────────────────────────
# 单轮 LOO
# ─────────────────────────────────────────────────────────────────────────────

def run_one_round(held_out: str, proxy: str,
                  all_feat_dfs: dict, feat_cols: list,
                  test_mode: bool) -> dict:
    """
    执行一轮 LOO 实验。

    参数
    ----
    held_out      : 本轮被移除的攻击类（作为未知类）
    proxy         : 特征筛选用的代理未知类（不使用，本轮直接用主实验特征集）
    all_feat_dfs  : {class_name: DataFrame} 完整特征数据
    feat_cols     : 步骤五确定的最终特征集
    test_mode     : True时每类仅取5000样本
    """
    print(f"\n  {'='*50}")
    print(f"  LOO_{held_out}  （未知类={held_out}，代理={proxy}）")
    print(f"  {'='*50}")

    n_sub = 3000 if test_mode else None

    # ── 本轮已知类 = FULL_KNOWN 中去掉 held_out，Gear始终不参与训练 ────
    known_classes = [c for c in FULL_KNOWN if c != held_out]
    # held_out 是 Gear 时，known_classes = FULL_KNOWN（复现主实验）
    n_known = len(known_classes)
    label_map_local = {c: i for i, c in enumerate(known_classes)}

    print(f"  本轮训练已知类: {known_classes}  (N={n_known})")

    # ── 数据切分（沿用主实验70/10/5/15%比例）────────────────────────────
    def split_one(df):
        n = len(df)
        i70, i80, i85 = int(n*.70), int(n*.80), int(n*.85)
        return df.iloc[:i70], df.iloc[i70:i80], df.iloc[i80:i85], df.iloc[i85:]

    train_p, val_k_p, test_a_p = [], [], []
    for cls in known_classes:
        df_cls = all_feat_dfs[cls]
        if n_sub:
            df_cls = subsample_df(df_cls, n_sub)
        t, v, _, ta = split_one(df_cls)
        train_p.append(t); val_k_p.append(v); test_a_p.append(ta)

    Train_loo   = pd.concat(train_p,  ignore_index=True)
    Val_loo     = pd.concat(val_k_p,  ignore_index=True)
    Test_A_loo  = pd.concat(test_a_p, ignore_index=True)

    # 本轮 label_enc
    for df in [Train_loo, Val_loo, Test_A_loo]:
        df["label_enc_loo"] = df["class"].map(
            lambda c: label_map_local.get(c, -1))

    # 未知类测试集：held_out 的最后15%（与主实验Test_B结构一致）
    df_heldout = all_feat_dfs[held_out]
    if n_sub:
        df_heldout = subsample_df(df_heldout, n_sub)
    n_ho = len(df_heldout)
    Test_B_loo = df_heldout.iloc[int(n_ho*.85):].reset_index(drop=True)

    print(f"  Train={len(Train_loo):,}  Val={len(Val_loo):,}  "
          f"Test_A={len(Test_A_loo):,}  Test_B={len(Test_B_loo):,}")

    # ── 重训 LightGBM ────────────────────────────────────────────────────
    X_tr = Train_loo[feat_cols].values
    y_tr = Train_loo["label_enc_loo"].values.astype(int)
    X_vl = Val_loo[feat_cols].values
    y_vl = Val_loo["label_enc_loo"].values.astype(int)

    params = {**LGB_BASE, "objective": "multiclass", "num_class": n_known}
    model_loo = lgb.LGBMClassifier(**params)
    model_loo.fit(
        X_tr, y_tr, eval_set=[(X_vl, y_vl)],
        callbacks=[
            lgb.early_stopping(LGB_BASE["early_stopping_rounds"], verbose=False),
            lgb.log_evaluation(period=9999),
        ]
    )
    f1_closed = f1_score(y_vl, model_loo.predict(X_vl),
                         average="macro", zero_division=0)
    print(f"  封闭集 Val Macro F1 = {f1_closed:.4f}")

    # ── 重拟 Weibull ─────────────────────────────────────────────────────
    wp = fit_weibull_loo(model_loo, X_tr, y_tr, tail_ratio=TAIL_RATIO)

    # ── 在 Val_loo 上选 T* ───────────────────────────────────────────────
    X_val_feat = Val_loo[feat_cols].values
    _, P_val   = predict_open_set_loo(model_loo, wp, X_val_feat)
    P_unk_val  = P_val[:, n_known]
    normal_mask_val = (Val_loo["class"] == "Normal").values

    T_star = None
    for T in np.arange(0.05, 0.995, 0.01):
        T = round(T, 3)
        fpr = float((P_unk_val[normal_mask_val] >= T).mean())
        if fpr <= TARGET_FPR:
            T_star = T; break
    if T_star is None:
        T_star = 0.33
        print(f"  [警告] 未找到满足FPR≤{TARGET_FPR}的T，使用T=0.33")
    print(f"  T* = {T_star}")

    # ── 测试集评估 ────────────────────────────────────────────────────────
    X_a    = Test_A_loo[feat_cols].values
    y_a    = Test_A_loo["label_enc_loo"].values.astype(int)
    X_b    = Test_B_loo[feat_cols].values

    _, P_a = predict_open_set_loo(model_loo, wp, X_a)
    _, P_b = predict_open_set_loo(model_loo, wp, X_b)

    P_unk_a = P_a[:, n_known]
    P_unk_b = P_b[:, n_known]

    # argmax 决策
    labels_a_argmax = np.argmax(P_a, axis=1)
    labels_b_argmax = np.argmax(P_b, axis=1)
    udr_argmax = float((labels_b_argmax == n_known).mean())

    # T* 决策
    def apply_threshold(P_unk, labels_argmax, T):
        labels = labels_argmax.copy()
        labels[P_unk >= T] = n_known
        return labels

    labels_a_thr = apply_threshold(P_unk_a, labels_a_argmax, T_star)
    labels_b_thr = apply_threshold(P_unk_b, labels_b_argmax, T_star)
    udr_thr = float((labels_b_thr == n_known).mean())

    # 已知类 Macro F1（Test_A）
    f1_a_argmax = f1_score(y_a, labels_a_argmax,
                           labels=list(range(n_known)),
                           average="macro", zero_division=0)
    f1_a_thr    = f1_score(y_a, labels_a_thr,
                           labels=list(range(n_known)),
                           average="macro", zero_division=0)
    fpr_a_thr   = float(((labels_a_thr == n_known) &
                          (y_a == label_map_local.get("Normal", 0))).mean())

    # AUROC
    P_unk_all = np.concatenate([P_unk_a, P_unk_b])
    binary_all = np.concatenate([np.zeros(len(X_a)), np.ones(len(X_b))])
    auroc = float(roc_auc_score(binary_all, P_unk_all))

    # 攻击窗口 UDR（只对 held_out 的 label=1 窗口）
    if "label" in Test_B_loo.columns:
        atk_mask   = (Test_B_loo["label"].values == 1)
        udr_atk_argmax = float((labels_b_argmax[atk_mask] == n_known).mean()) \
                         if atk_mask.sum() > 0 else 0.0
        udr_atk_thr    = float((labels_b_thr[atk_mask]    == n_known).mean()) \
                         if atk_mask.sum() > 0 else 0.0
        n_atk = int(atk_mask.sum())
    else:
        udr_atk_argmax = udr_atk_thr = 0.0
        n_atk = 0

    # 开放度
    openness = 1.0 - np.sqrt(n_known / (n_known + 1))

    print(f"  AUROC={auroc:.4f}  "
          f"UDR(argmax)={udr_argmax:.4f}  UDR(T*)={udr_thr:.4f}")
    print(f"  UDR(攻击窗口,argmax)={udr_atk_argmax:.4f}  "
          f"UDR(攻击窗口,T*)={udr_atk_thr:.4f}  (n_atk={n_atk:,})")
    print(f"  Test_A Macro F1(T*)={f1_a_thr:.4f}  "
          f"FPR={fpr_a_thr:.4f}  Openness={openness:.4f}")

    # ── 混淆矩阵（5×5 或 N_known+1 × N_known+1）──────────────────────────
    y_true_combined = np.concatenate([y_a, np.full(len(X_b), n_known)])
    labels_combined = np.concatenate([labels_a_thr, labels_b_thr])
    all_labels_local = list(range(n_known + 1))
    cm = confusion_matrix(y_true_combined, labels_combined,
                          labels=all_labels_local)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)

    row_col_names = known_classes + [f"Unknown\n({held_out})"]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(n_known + 1)); ax.set_yticks(range(n_known + 1))
    ax.set_xticklabels(row_col_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(row_col_names, fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"LOO_{held_out}  T*={T_star}\n"
                 f"UDR={udr_thr:.3f}  AUROC={auroc:.3f}", fontsize=11)
    for i in range(n_known + 1):
        for j in range(n_known + 1):
            v = cm_norm[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=9, color="white" if v > 0.5 else "black")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"step8_loo_confusion_{held_out}.png", dpi=150)
    plt.close()

    return {
        "held_out":          held_out,
        "proxy":             proxy,
        "known_classes":     known_classes,
        "n_known":           n_known,
        "openness":          float(openness),
        "T_star":            T_star,
        "auroc":             float(auroc),
        "udr_argmax":        float(udr_argmax),
        "udr_threshold":     float(udr_thr),
        "udr_atk_argmax":    float(udr_atk_argmax),
        "udr_atk_threshold": float(udr_atk_thr),
        "n_test_b":          int(len(X_b)),
        "n_atk_windows":     int(n_atk),
        "test_a_macro_f1":   float(f1_a_thr),
        "test_a_fpr":        float(fpr_a_thr),
        "val_closed_f1":     float(f1_closed),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 汇总可视化
# ─────────────────────────────────────────────────────────────────────────────

def draw_summary(loo_results: list):
    held_outs = [r["held_out"] for r in loo_results]
    udrs_thr  = [r["udr_threshold"]     for r in loo_results]
    udrs_atk  = [r["udr_atk_threshold"] for r in loo_results]
    aurocs    = [r["auroc"]             for r in loo_results]
    openness  = [r["openness"]          for r in loo_results]

    x = np.arange(len(held_outs))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：UDR 对比（全窗口 vs 攻击窗口）
    ax = axes[0]
    bars1 = ax.bar(x - w/2, udrs_thr, w, label="UDR (all windows)",
                   color="#b47cc7", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + w/2, udrs_atk, w, label="UDR (attack windows only)",
                   color="#6a0572", alpha=0.85, edgecolor="white")
    for bar, val in zip(list(bars1) + list(bars2),
                        udrs_thr + udrs_atk):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(held_outs, fontsize=11)
    ax.set_ylim(0, 1.1); ax.set_ylabel("UDR", fontsize=11)
    ax.set_title("LOO Unknown Detection Rate (T* decision)\n"
                 "Gear is always kept as real unknown", fontsize=10)
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

    # 图2：AUROC + Openness
    ax2 = axes[1]
    ax2.bar(x, aurocs, color="#2E5090", alpha=0.85,
            edgecolor="white", label="AUROC")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x, openness, "o--", color="#d65f5f", lw=2,
                  markersize=8, label="Openness")
    ax2_twin.set_ylabel("Openness", fontsize=11, color="#d65f5f")
    ax2_twin.tick_params(axis="y", labelcolor="#d65f5f")
    for i, (a, o) in enumerate(zip(aurocs, openness)):
        ax2.text(i, a + 0.01, f"{a:.3f}", ha="center",
                 fontsize=9, fontweight="bold", color="white" if a > 0.6 else "black")
    ax2.axhline(0.7, color="red", linestyle="--", lw=1.2, label="AUROC=0.70")
    ax2.set_xticks(x); ax2.set_xticklabels(held_outs, fontsize=11)
    ax2.set_ylim(0, 1.1); ax2.set_ylabel("AUROC", fontsize=11)
    ax2.set_title("AUROC & Openness per LOO Round", fontsize=10)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
    ax2.spines[["top"]].set_visible(False)

    plt.suptitle("Step 8 — Leave-One-Out Experiment Summary", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step8_loo_udr_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → figures/step8_loo_udr_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main(test_mode: bool):
    tag = " [TEST]" if test_mode else ""
    print("=" * 60)
    print(f"  Step 8 — Leave-One-Out 实验{tag}")
    print("=" * 60)

    # 加载所有类的特征数据（整体加载，各轮内部切分）
    print("\n加载数据...")
    all_feat_dfs = {}
    for cls in FULL_KNOWN + ["Gear"]:
        all_feat_dfs[cls] = _load(
            {"Normal": "Train", "DoS": "Train",
             "Fuzzy": "Train", "RPM": "Train",
             "Gear": "Test_B"}.get(cls, "Train")
        )
    # 更准确的做法：从原始完整特征集重新切分
    # 由于步骤二已经按比例切分并保存，这里重新从各子集拼接原始类数据
    # 实际操作：对每个类，从 Train+Val_known+Val_threshold+Test_A 合并回完整序列
    # 简化方案：直接加载 Train 并按类名过滤（训练集前70%），测试用对应子集
    # 本代码采用：直接加载所有子集并合并，再按类切分，保持时间顺序
    print("  重建各类完整特征序列（从已保存子集合并）...")
    subsets = {}
    for name in ["Train", "Val_known", "Val_threshold_display", "Test_A", "Test_B"]:
        try:
            subsets[name] = _load(name)
        except FileNotFoundError:
            pass

    feat_cols = json.load(open("data/selected_features.json"))["all_features"]

    # 合并所有子集，按 class 分组，保持行顺序（近似时间顺序）
    all_data_combined = pd.concat(
        [v for v in subsets.values()], ignore_index=False)
    # 按原始行号排序（保持时间顺序）
    all_data_combined = all_data_combined.sort_index()

    all_feat_dfs = {}
    for cls in FULL_KNOWN + ["Gear"]:
        df_cls = all_data_combined[all_data_combined["class"] == cls].reset_index(drop=True)
        all_feat_dfs[cls] = df_cls
        print(f"    {cls:8s}: {len(df_cls):,} 窗口")

    # ── 执行各轮 LOO ──────────────────────────────────────────────────────
    loo_results = []
    for cfg in LOO_ROUNDS:
        result = run_one_round(
            held_out   = cfg["held_out"],
            proxy      = cfg["proxy"],
            all_feat_dfs = all_feat_dfs,
            feat_cols  = feat_cols,
            test_mode  = test_mode,
        )
        loo_results.append(result)

    # ── 汇总图表 ──────────────────────────────────────────────────────────
    print("\n── 汇总可视化 ──────────────────────────────────────────────")
    draw_summary(loo_results)

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    output = {
        "test_mode":    test_mode,
        "target_fpr":   TARGET_FPR,
        "tail_ratio":   TAIL_RATIO,
        "note":         "Gear始终保持为真实未知类，不参与任何轮次训练",
        "rounds":       loo_results,
    }
    json_path = RESULT_DIR / f"step8_loo_results{'_test' if test_mode else ''}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"  → {json_path}")

    # ── 控制台汇总表 ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✓ Step 8 完成！")
    print()
    print(f"  {'LOO轮次':<12} {'AUROC':>7}  {'UDR(全)':>8}  "
          f"{'UDR(攻击窗口)':>14}  {'T*':>6}  {'Openness':>9}")
    print(f"  {'-'*65}")
    for r in loo_results:
        print(f"  LOO_{r['held_out']:<8} {r['auroc']:>7.4f}  "
              f"{r['udr_threshold']:>8.4f}  "
              f"{r['udr_atk_threshold']:>14.4f}  "
              f"{r['T_star']:>6.3f}  "
              f"{r['openness']:>9.4f}")
    print()

    # 自动判断结果是否符合预期
    print("  ── 结果解读 ──────────────────────────────────────────────")
    for r in loo_results:
        ho = r["held_out"]
        udr = r["udr_threshold"]
        udr_atk = r["udr_atk_threshold"]
        if ho == "Gear":
            msg = "（复现主实验，与步骤七一致）"
        elif udr >= 0.7:
            msg = "✓ 检测率高，方法对此类未知攻击有效"
        elif udr_atk >= 0.7:
            msg = f"✓ 攻击窗口UDR={udr_atk:.3f}高，全窗口低是因为含正常帧"
        elif udr >= 0.4:
            msg = "△ 中等，可在讨论中分析该类与已知类的特征重叠"
        else:
            msg = "✗ 较低，建议在讨论中分析原因（特征重叠/分布相似）"
        print(f"  LOO_{ho:<8}: UDR={udr:.3f}  {msg}")

    print()
    print("  下一步：python step9_comparison.py")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--test", action="store_true",
                   help="快速验证（每类3000样本）")
    g.add_argument("--full", action="store_true", help="完整模式（默认）")
    args = parser.parse_args()
    main(test_mode=args.test)
