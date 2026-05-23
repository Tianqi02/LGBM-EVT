"""
Step 7 — 阈值确定与测试集最终评估
====================================
7.1  T* 选取：在 Val_known（纯已知类）上，FPR ≤ TARGET_FPR 约束法
7.2  argmax 决策 & T* 决策并行报告（Test_A / Test_B）
7.3  UDR-FPR 展示曲线（Val_threshold_display，仅画图）

输出文件：
  results/step7_threshold.json
  results/step7_main_results.json
  figures/step7_confusion_openset.png    （5×5 归一化混淆矩阵）
  figures/step7_threshold_sweep_display.png
  figures/step7_p_unknown_testB.png      （Test_B P_unknown 分布）

依赖：scikit-learn matplotlib
"""

import json, pickle, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, confusion_matrix, roc_auc_score, accuracy_score
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  路径与配置
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models")
FIG_DIR    = Path("figures");  FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR = Path("results");  RESULT_DIR.mkdir(exist_ok=True)
SRC_DIR    = Path("src")

# 把 src/ 加入路径，导入 weibull_module
sys.path.insert(0, str(SRC_DIR))
from weibull_module import predict_open_set, load_weibull_params, entropy_unknown_score

LABEL_MAP   = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
IDX_TO_NAME = {v: k for k, v in LABEL_MAP.items()}
N_KNOWN     = 4          # Unknown 的 label 索引
ALL_NAMES   = [IDX_TO_NAME[i] for i in range(N_KNOWN)] + ["Unknown"]

TARGET_FPR  = 0.05       # T* 选取约束：FPR ≤ 5%

# ─────────────────────────────────────────────────────────────────────────────
# 1.  加载数据、模型、Weibull 参数
# ─────────────────────────────────────────────────────────────────────────────

def _load(name):
    for s in (".parquet", ".csv"):
        p = DATA_DIR / f"{name}{s}"
        if p.exists():
            return pd.read_parquet(p) if s == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"{name} 不存在")


def load_all():
    print("加载数据、模型、Weibull参数...")
    Val_known    = _load("Val_known")
    Val_display  = _load("Val_threshold_display")
    Test_A       = _load("Test_A")
    Test_B       = _load("Test_B")
    feat_cols    = json.load(open("data/selected_features.json"))["all_features"]

    with open(MODEL_DIR / "lgbm_final.pkl", "rb") as f:
        model = pickle.load(f)
    weibull_params = load_weibull_params(str(MODEL_DIR / "weibull_params.json"))

    print(f"  Val_known   : {len(Val_known):,}")
    print(f"  Val_display : {len(Val_display):,}  "
          f"（Gear {(Val_display['class']=='Gear').sum():,}）")
    print(f"  Test_A      : {len(Test_A):,}")
    print(f"  Test_B(Gear): {len(Test_B):,}")
    print(f"  特征维度    : {len(feat_cols)}")

    # 读取步骤六选出的最优方案
    calib_path = RESULT_DIR / "step6_calibration.json"
    best_method = "EVT_CDF"
    if calib_path.exists():
        calib = json.load(open(calib_path))
        best_method = calib.get("best_method", "EVT_CDF")
    print(f"  步骤六最优方案: {best_method}")

    return (Val_known, Val_display, Test_A, Test_B,
            feat_cols, model, weibull_params, best_method)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  统一的"未知类得分"计算接口
# ─────────────────────────────────────────────────────────────────────────────

def get_unknown_scores(model, weibull_params, X, method="EVT_CDF"):
    """
    根据步骤六选出的最优方案计算每个样本的未知类得分。
    返回 (P_unknown_scores, P_matrix_or_None)
    """
    if method == "EVT_CDF":
        _, P_matrix = predict_open_set(model, weibull_params, X)
        return P_matrix[:, N_KNOWN], P_matrix
    elif method == "Entropy":
        scores = entropy_unknown_score(model, X)
        return scores, None
    elif method == "1-p_max":
        scores = 1.0 - model.predict_proba(X).max(axis=1)
        return scores, None
    else:
        _, P_matrix = predict_open_set(model, weibull_params, X)
        return P_matrix[:, N_KNOWN], P_matrix


def argmax_labels(P_matrix):
    """从 P_matrix (n, N+1) 取 argmax，N = Unknown。"""
    return np.argmax(P_matrix, axis=1)


def threshold_labels(P_unknown, T, known_labels_argmax):
    """T* 决策：P_unknown ≥ T → Unknown，否则保留 argmax 已知类。"""
    labels = known_labels_argmax.copy()
    labels[P_unknown >= T] = N_KNOWN
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# 3.  7.1  T* 选取
# ─────────────────────────────────────────────────────────────────────────────

def select_threshold(model, weibull_params, Val_known, feat_cols, best_method):
    print(f"\n── 7.1  T* 选取（Val_known，FPR ≤ {TARGET_FPR*100:.0f}% 约束）──────────")

    X_val = Val_known[feat_cols].values
    P_unk, _ = get_unknown_scores(model, weibull_params, X_val, best_method)

    normal_mask = (Val_known["class"] == "Normal").values

    T_star     = None
    T_star_fpr = None
    scan_log   = []

    for T in np.arange(0.05, 0.995, 0.01):
        T = round(T, 3)
        fpr = (P_unk[normal_mask] >= T).mean()
        scan_log.append({"T": T, "fpr": float(fpr)})
        if fpr <= TARGET_FPR and T_star is None:
            T_star     = T
            T_star_fpr = float(fpr)

    if T_star is None:
        # 放宽到找 FPR 最小值对应的 T
        best = min(scan_log, key=lambda r: r["fpr"])
        T_star     = best["T"]
        T_star_fpr = best["fpr"]
        print(f"  [警告] 无T满足FPR≤{TARGET_FPR:.0%}，取FPR最小的 T={T_star}")

    print(f"  T* = {T_star}  对应 FPR = {T_star_fpr:.4f}")

    # 同时记录 P_unknown 统计（帮助理解T*的位置）
    for cls_name, cls_idx in LABEL_MAP.items():
        m = (Val_known["class"] == cls_name).values
        if m.sum() > 0:
            pu = P_unk[m]
            print(f"  {cls_name:8s}: P_unk均值={pu.mean():.4f}  "
                  f"中位数={np.median(pu):.4f}  "
                  f"≥T*比例={( pu >= T_star).mean():.4f}")

    result = {
        "T_star":      T_star,
        "T_star_fpr":  T_star_fpr,
        "target_fpr":  TARGET_FPR,
        "best_method": best_method,
        "scan_log":    scan_log,
    }
    with open(RESULT_DIR / "step7_threshold.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"  → results/step7_threshold.json")

    return T_star


# ─────────────────────────────────────────────────────────────────────────────
# 4.  指标计算辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics_known(labels_pred, y_true_known, label_names):
    """
    在 Test_A（已知类）上计算封闭集指标。
    y_true_known: 整数标签 0~3
    labels_pred:  预测标签，可能含 N_KNOWN(Unknown)
    """
    # 已知类 F1（将 Unknown 预测视为错误）
    f1_macro = f1_score(y_true_known, labels_pred,
                        labels=list(range(N_KNOWN)),
                        average="macro", zero_division=0)
    f1_per   = f1_score(y_true_known, labels_pred,
                        labels=list(range(N_KNOWN)),
                        average=None, zero_division=0)

    # Accuracy（含Unknown作为额外错误类）
    acc = accuracy_score(y_true_known, labels_pred)

    # FPR：Normal样本被判为Unknown的比例
    normal_mask = (y_true_known == 0)
    fpr_to_unk  = float((labels_pred[normal_mask] == N_KNOWN).mean())

    return {
        "accuracy":     float(acc),
        "macro_f1":     float(f1_macro),
        "per_class_f1": {label_names[i]: float(f1_per[i])
                         for i in range(N_KNOWN)},
        "fpr_to_unknown": fpr_to_unk,
    }


def compute_udr(labels_pred, gear_true_label=None):
    """UDR = Gear样本被判为Unknown的比例。"""
    # Test_B 里全是Gear（label_enc=-1）
    return float((labels_pred == N_KNOWN).mean())


def draw_confusion(labels_true, labels_pred, title, save_path,
                   row_names=None, col_names=None):
    """
    绘制归一化混淆矩阵。
    row_names / col_names 为 5 类标签。
    """
    all_labels = list(range(N_KNOWN + 1))
    cm = confusion_matrix(labels_true, labels_pred, labels=all_labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.divide(cm.astype(float), row_sums,
                         where=(row_sums != 0))

    names = row_names or ALL_NAMES
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(N_KNOWN + 1))
    ax.set_yticks(range(N_KNOWN + 1))
    ax.set_xticklabels(col_names or ALL_NAMES,
                       rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=12)
    for i in range(N_KNOWN + 1):
        for j in range(N_KNOWN + 1):
            val = cm_norm[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9,
                        color="white" if val > 0.5 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  7.2  测试集最终评估
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_test(model, weibull_params, Test_A, Test_B,
                  feat_cols, best_method, T_star):
    print(f"\n── 7.2  测试集最终评估 ────────────────────────────────────────")

    # ── Test_A：已知类 ────────────────────────────────────────────────────
    X_a    = Test_A[feat_cols].values
    y_a    = Test_A["label_enc"].values.astype(int)   # 0~3

    P_unk_a, P_mat_a = get_unknown_scores(
        model, weibull_params, X_a, best_method)
    if P_mat_a is None:   # Entropy / 1-p_max 无 P_matrix
        _, P_mat_a = predict_open_set(model, weibull_params, X_a)

    labels_argmax_a   = argmax_labels(P_mat_a)
    labels_threshold_a = threshold_labels(P_unk_a, T_star, labels_argmax_a)

    # ── Test_B：Gear（全部是未知类）──────────────────────────────────────
    X_b    = Test_B[feat_cols].values

    P_unk_b, P_mat_b = get_unknown_scores(
        model, weibull_params, X_b, best_method)
    if P_mat_b is None:
        _, P_mat_b = predict_open_set(model, weibull_params, X_b)

    labels_argmax_b    = argmax_labels(P_mat_b)
    labels_threshold_b = threshold_labels(P_unk_b, T_star, labels_argmax_b)

    # ── AUROC（合并A+B）──────────────────────────────────────────────────
    P_unk_all  = np.concatenate([P_unk_a, P_unk_b])
    binary_all = np.concatenate([np.zeros(len(X_a)), np.ones(len(X_b))])
    auroc      = roc_auc_score(binary_all, P_unk_all)

    # ── 计算指标 ──────────────────────────────────────────────────────────
    def report(dec_name, labels_a, labels_b):
        m_a = compute_metrics_known(labels_a, y_a, IDX_TO_NAME)
        udr = compute_udr(labels_b)
        print(f"\n  [{dec_name}]")
        print(f"    Test_A  Macro F1 = {m_a['macro_f1']:.4f}  "
              f"Accuracy = {m_a['accuracy']:.4f}  "
              f"FPR(Normal→Unk) = {m_a['fpr_to_unknown']:.4f}")
        for k, v in m_a["per_class_f1"].items():
            print(f"      {k:8s} F1 = {v:.4f}")
        print(f"    Test_B  UDR(Gear→Unk) = {udr:.4f}  "
              f"({int(udr*len(labels_b)):,}/{len(labels_b):,})")
        return m_a, udr

    print(f"\n  AUROC（P_unknown，Gear vs 已知类，Test_A+B合并）: {auroc:.4f}")
    print(f"  T* = {T_star}")

    m_argmax, udr_argmax = report("argmax决策（无需T*）",
                                   labels_argmax_a, labels_argmax_b)
    m_thresh, udr_thresh = report(f"T*决策（T*={T_star}）",
                                   labels_threshold_a, labels_threshold_b)

    # ── 混淆矩阵（5×5，Test_A + Test_B合并）──────────────────────────────
    # 真实标签：Test_A用0~3，Test_B用4（Unknown）
    y_true_combined = np.concatenate([y_a,
                                       np.full(len(X_b), N_KNOWN, dtype=int)])

    for dec_name, labels_a, labels_b, suffix in [
        ("argmax",    labels_argmax_a,    labels_argmax_b,    "argmax"),
        (f"T*={T_star}", labels_threshold_a, labels_threshold_b, "threshold"),
    ]:
        combined_pred = np.concatenate([labels_a, labels_b])
        draw_confusion(
            y_true_combined, combined_pred,
            title=f"Open-Set Confusion Matrix ({dec_name})\n"
                  f"Test_A+B  AUROC={auroc:.4f}",
            save_path=FIG_DIR / f"step7_confusion_openset_{suffix}.png",
        )
    print(f"\n  → figures/step7_confusion_openset_argmax.png")
    print(f"  → figures/step7_confusion_openset_threshold.png")

    # ── Test_B P_unknown 分布图 ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    # 已知类 P_unknown（以 Normal 为代表）
    pu_normal = P_unk_a[y_a == 0]
    pd.Series(pu_normal).plot.kde(ax=ax, label="Normal (known)",
                                   color="#4878cf", lw=2)
    pd.Series(P_unk_b).plot.kde(ax=ax, label="Gear (unknown)",
                                 color="#b47cc7", lw=2.5, linestyle="--")
    ax.axvline(T_star, color="red", linestyle=":", lw=2,
               label=f"T*={T_star}")
    ax.set_xlabel("P_unknown", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"P_unknown Distribution: Normal vs Gear (Test sets)\n"
                 f"UDR(argmax)={udr_argmax:.3f}  "
                 f"UDR(T*={T_star})={udr_thresh:.3f}", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step7_p_unknown_testB.png", dpi=150)
    plt.close()
    print(f"  → figures/step7_p_unknown_testB.png")

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    results = {
        "T_star":       T_star,
        "best_method":  best_method,
        "auroc":        float(auroc),
        "argmax_decision": {
            "Test_A": m_argmax,
            "Test_B_udr": float(udr_argmax),
        },
        "threshold_decision": {
            "Test_A": m_thresh,
            "Test_B_udr": float(udr_thresh),
        },
        "P_unknown_stats": {
            "Test_B_gear_mean":   float(P_unk_b.mean()),
            "Test_B_gear_median": float(np.median(P_unk_b)),
            "Test_A_normal_mean": float(P_unk_a[y_a==0].mean()),
        }
    }
    with open(RESULT_DIR / "step7_main_results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → results/step7_main_results.json")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6.  7.3  UDR-FPR 展示曲线（Val_threshold_display）
# ─────────────────────────────────────────────────────────────────────────────

def draw_display_curves(model, weibull_params,
                         Val_display, feat_cols, best_method, T_star):
    print(f"\n── 7.3  UDR-FPR 展示曲线（Val_threshold_display）──────────")

    X_disp    = Val_display[feat_cols].values
    gear_mask = (Val_display["class"] == "Gear").values
    known_mask = ~gear_mask
    y_known   = Val_display["label_enc"].values[known_mask].astype(int)
    # 将 -1（Gear）替换为已知类中最常见的类，仅用于计算已知类F1
    # （已知类F1只看 known_mask 里的样本）

    P_unk, P_mat = get_unknown_scores(
        model, weibull_params, X_disp, best_method)
    if P_mat is None:
        _, P_mat = predict_open_set(model, weibull_params, X_disp)

    labels_argmax = argmax_labels(P_mat)
    normal_mask_d = (Val_display["class"] == "Normal").values

    T_range = np.arange(0.05, 0.96, 0.01)
    udrs, fprs, f1s = [], [], []

    for T in T_range:
        T = round(T, 3)
        # UDR：Gear → Unknown
        udr = float((P_unk[gear_mask] >= T).mean())
        # FPR：Normal → Unknown
        fpr = float((P_unk[normal_mask_d] >= T).mean())
        # 已知类F1：对 known_mask 样本，用T*决策
        labels_k = threshold_labels(P_unk[known_mask],
                                     T,
                                     labels_argmax[known_mask])
        f1 = f1_score(y_known, labels_k,
                      labels=list(range(N_KNOWN)),
                      average="macro", zero_division=0)
        udrs.append(udr); fprs.append(fpr); f1s.append(float(f1))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(T_range, udrs, color="#b47cc7", lw=2, label="UDR (Gear→Unknown)")
    ax.plot(T_range, fprs, color="#d65f5f", lw=2, label="FPR (Normal→Unknown)")
    ax.plot(T_range, f1s,  color="#4878cf", lw=2, label="Known-class Macro F1")
    ax.axvline(T_star, color="black", linestyle="--", lw=1.5,
               label=f"T*={T_star} (from Val_known)")
    ax.set_xlabel("Threshold T", fontsize=12)
    ax.set_ylabel("Rate / Score", fontsize=12)
    ax.set_title("UDR-FPR-F1 vs Threshold\n"
                 "(Val_threshold_display — for visualization only, "
                 "T* is NOT selected from this set)", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim(0.05, 0.95); ax.set_ylim(-0.02, 1.05)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step7_threshold_sweep_display.png", dpi=150)
    plt.close()
    print(f"  → figures/step7_threshold_sweep_display.png")

    # 保存曲线数据
    curve_data = [{"T": float(T_range[i]), "udr": udrs[i],
                   "fpr": fprs[i], "f1": f1s[i]}
                  for i in range(len(T_range))]
    with open(RESULT_DIR / "step7_display_curves.json", "w") as f:
        json.dump({"T_star": T_star, "curves": curve_data}, f, indent=2)
    print(f"  → results/step7_display_curves.json")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Step 7 — 阈值确定与测试集最终评估")
    print("=" * 60)

    (Val_known, Val_display, Test_A, Test_B,
     feat_cols, model, weibull_params, best_method) = load_all()

    # 7.1  T* 选取
    T_star = select_threshold(
        model, weibull_params, Val_known, feat_cols, best_method)

    # 7.2  测试集最终评估
    results = evaluate_test(
        model, weibull_params, Test_A, Test_B,
        feat_cols, best_method, T_star)

    # 7.3  展示曲线
    draw_display_curves(
        model, weibull_params, Val_display, feat_cols, best_method, T_star)

    # ── 控制台汇总 ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✓ Step 7 完成！")
    print()
    print(f"  T* = {T_star}  （在Val_known上FPR≤{TARGET_FPR:.0%}约束）")
    print(f"  最优方案 = {best_method}")
    print(f"  AUROC = {results['auroc']:.4f}")
    print()
    print("  ┌─────────────────────┬────────────┬────────────┐")
    print("  │ 指标                │ argmax决策  │ T*决策      │")
    print("  ├─────────────────────┼────────────┼────────────┤")

    def fmt(v): return f"{v:.4f}"
    a = results["argmax_decision"]
    t = results["threshold_decision"]
    rows = [
        ("Test_A Macro F1",    fmt(a["Test_A"]["macro_f1"]),   fmt(t["Test_A"]["macro_f1"])),
        ("Test_A FPR→Unk",     fmt(a["Test_A"]["fpr_to_unknown"]), fmt(t["Test_A"]["fpr_to_unknown"])),
        ("Test_B UDR(Gear)",   fmt(a["Test_B_udr"]),           fmt(t["Test_B_udr"])),
    ]
    for name, v1, v2 in rows:
        print(f"  │ {name:<20}│ {v1:<11}│ {v2:<11}│")
    print("  └─────────────────────┴────────────┴────────────┘")
    print()
    print("  输出文件：")
    print("    results/step7_threshold.json")
    print("    results/step7_main_results.json")
    print("    results/step7_display_curves.json")
    print("    figures/step7_confusion_openset_argmax.png")
    print("    figures/step7_confusion_openset_threshold.png")
    print("    figures/step7_p_unknown_testB.png")
    print("    figures/step7_threshold_sweep_display.png")
    print()
    print("  下一步：python step8_loo.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
