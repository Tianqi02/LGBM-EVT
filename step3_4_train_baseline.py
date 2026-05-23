"""
Step 3 & 4 — 训练基础 LightGBM 分类器 + 封闭集基线记录
=======================================================
Step 3：
  - 加载 Train.parquet / Val_known.parquet
  - 训练四分类 LightGBM（Normal=0, DoS=1, Fuzzy=2, RPM=3）
  - Val_known 作为早停集
  - 保存 models/lgbm_base.pkl

Step 4：
  - 在 Val_known 上记录封闭集基线性能
  - 输出：归一化混淆矩阵、逐类F1、p_max KDE图
  - 所有数字写入 results/step4_baseline.json

依赖：lightgbm pandas numpy scikit-learn matplotlib
      pip install lightgbm scikit-learn matplotlib
"""

import json, pickle, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'   # 避免中文乱码
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  路径配置
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models");   MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR    = Path("figures");  FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR = Path("results");  RESULT_DIR.mkdir(exist_ok=True)

FEAT_JSON  = Path("data/selected_features.json")

# 类别映射
LABEL_MAP   = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
IDX_TO_NAME = {v: k for k, v in LABEL_MAP.items()}
CLASS_NAMES = [IDX_TO_NAME[i] for i in range(4)]

# LightGBM 超参数（可调）
LGB_PARAMS = dict(
    objective        = "multiclass",
    num_class        = 4,
    metric           = "multi_logloss",
    num_leaves       = 63,
    max_depth        = 8,
    learning_rate    = 0.05,
    n_estimators     = 500,
    early_stopping_rounds = 30,
    verbose          = -1,
    random_state     = 42,
    n_jobs           = -1,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  加载数据
# ─────────────────────────────────────────────────────────────────────────────

def _load(name: str) -> pd.DataFrame:
    """优先 Parquet，降级 CSV。"""
    p_pq  = DATA_DIR / f"{name}.parquet"
    p_csv = DATA_DIR / f"{name}.csv"
    if p_pq.exists():
        return pd.read_parquet(p_pq)
    elif p_csv.exists():
        return pd.read_csv(p_csv)
    else:
        raise FileNotFoundError(f"{name}.parquet / {name}.csv 均不存在于 {DATA_DIR}")


def load_data():
    print("加载数据集...")
    Train     = _load("Train")
    Val_known = _load("Val_known")

    # 读取特征列列表
    if FEAT_JSON.exists():
        feat_cols = json.load(open(FEAT_JSON))["all_features"]
    else:
        # 后备：排除元数据列
        feat_cols = [c for c in Train.columns
                     if c not in ("label", "class", "label_enc", "window_start_ts")]

    print(f"  Train    : {len(Train):,} 样本  |  特征维度: {len(feat_cols)}")
    print(f"  Val_known: {len(Val_known):,} 样本")

    # 验证 label_enc 存在
    for df, name in [(Train, "Train"), (Val_known, "Val_known")]:
        if "label_enc" not in df.columns:
            raise ValueError(f"{name} 缺少 label_enc 列，请重新运行步骤二。")
        n_invalid = (df["label_enc"] == -1).sum()
        if n_invalid > 0:
            raise ValueError(f"{name} 中有 {n_invalid} 个 label_enc=-1（未知类），"
                             "这些样本不应出现在训练集中。")

    return Train, Val_known, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Step 3 — 训练 LightGBM
# ─────────────────────────────────────────────────────────────────────────────

def train_lgbm(Train, Val_known, feat_cols):
    print("\n" + "="*60)
    print("  Step 3 — 训练基础 LightGBM 分类器")
    print("="*60)

    X_train = Train[feat_cols].values
    y_train = Train["label_enc"].values.astype(int)
    X_val   = Val_known[feat_cols].values
    y_val   = Val_known["label_enc"].values.astype(int)

    # 类别分布
    print("\n  Train 类别分布：")
    for cls, cnt in zip(*np.unique(y_train, return_counts=True)):
        print(f"    {IDX_TO_NAME[cls]:8s}（{cls}）: {cnt:>8,}")

    print("\n  训练中...")
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(LGB_PARAMS["early_stopping_rounds"],
                                      verbose=False),
                   lgb.log_evaluation(period=50)]
    )

    best_iter = model.best_iteration_
    print(f"\n  最优迭代轮次: {best_iter}")

    # Val_known 上的封闭集性能（初步确认）
    y_pred_val = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred_val)
    f1  = f1_score(y_val, y_pred_val, average="macro")
    print(f"  Val_known  Accuracy: {acc:.4f}  宏平均F1: {f1:.4f}")

    # 保存模型
    model_path = MODEL_DIR / "lgbm_base.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n  → 模型保存: {model_path}")

    return model, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Step 4 — 封闭集基线记录
# ─────────────────────────────────────────────────────────────────────────────

def record_baseline(model, Val_known, feat_cols):
    print("\n" + "="*60)
    print("  Step 4 — 封闭集基线记录")
    print("="*60)

    X_val = Val_known[feat_cols].values
    y_val = Val_known["label_enc"].values.astype(int)

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)          # shape (N, 4)
    p_max  = y_prob.max(axis=1)                  # 每个样本最大softmax概率

    # ── 整体指标 ───────────────────────────────────────────────────────────
    acc  = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_val, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_val, y_pred, average="macro", zero_division=0)

    print(f"\n  整体指标（Val_known）：")
    print(f"    Accuracy       : {acc:.4f}")
    print(f"    宏平均Precision: {prec:.4f}")
    print(f"    宏平均Recall   : {rec:.4f}")
    print(f"    宏平均F1       : {f1_m:.4f}")

    # ── 逐类 F1 ───────────────────────────────────────────────────────────
    f1_per = f1_score(y_val, y_pred, average=None, zero_division=0)
    print("\n  逐类 F1：")
    per_class_f1 = {}
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:8s}: {f1_per[i]:.4f}")
        per_class_f1[name] = float(f1_per[i])

    # ── 误报率 FPR（Normal 被误判为攻击类）───────────────────────────────
    normal_mask = (y_val == 0)
    n_normal    = normal_mask.sum()
    n_normal_fp = ((y_pred != 0) & normal_mask).sum()
    fpr_normal  = n_normal_fp / n_normal if n_normal > 0 else 0.0
    print(f"\n  误报率 FPR（Normal→攻击类）: {fpr_normal:.4f}  "
          f"（{n_normal_fp}/{n_normal}）")

    # ── 归一化混淆矩阵 ────────────────────────────────────────────────────
    cm = confusion_matrix(y_val, y_pred, labels=list(range(4)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Closed-Set Confusion Matrix (Val_known, normalized)", fontsize=12)
    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color="white" if val > 0.5 else "black")
    plt.tight_layout()
    cm_path = FIG_DIR / "step4_confusion_base.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n  → 混淆矩阵图: {cm_path}")

    # ── p_max KDE 曲线 ────────────────────────────────────────────────────
    colors = {"Normal": "#4878cf", "DoS": "#d65f5f",
              "Fuzzy": "#e09f3e", "RPM": "#6acc65"}

    fig, ax = plt.subplots(figsize=(8, 4))
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask = (y_val == cls_idx)
        vals = pd.Series(p_max[mask])
        if len(vals) > 1:
            vals.plot.kde(ax=ax, label=cls_name,
                          color=colors[cls_name], linewidth=2)
    ax.set_xlabel("p_max (max softmax probability)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("p_max Distribution by Class (Val_known, closed-set)", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    pmax_path = FIG_DIR / "step4_pmax_dist.png"
    plt.savefig(pmax_path, dpi=150)
    plt.close()
    print(f"  → p_max KDE 图: {pmax_path}")

    # ── 保存 JSON ─────────────────────────────────────────────────────────
    baseline = {
        "accuracy":        float(acc),
        "macro_precision": float(prec),
        "macro_recall":    float(rec),
        "macro_f1":        float(f1_m),
        "per_class_f1":    per_class_f1,
        "fpr_normal":      float(fpr_normal),
        "n_normal_samples": int(n_normal),
        "n_normal_fp":     int(n_normal_fp),
        "confusion_matrix_raw": cm.tolist(),
        "p_max_stats": {
            cls_name: {
                "mean":   float(p_max[y_val == i].mean()),
                "median": float(np.median(p_max[y_val == i])),
                "p10":    float(np.percentile(p_max[y_val == i], 10)),
                "p90":    float(np.percentile(p_max[y_val == i], 90)),
            }
            for i, cls_name in enumerate(CLASS_NAMES)
        }
    }

    json_path = RESULT_DIR / "step4_baseline.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
    print(f"  → 基线数字: {json_path}")

    # ── 控制台汇总 ────────────────────────────────────────────────────────
    print("\n  ── 封闭集基线汇总 ──────────────────────────────────────")
    print(f"  {'指标':<20} {'数值':>10}")
    print(f"  {'-'*32}")
    print(f"  {'Accuracy':<20} {acc:>10.4f}")
    print(f"  {'Macro Precision':<20} {prec:>10.4f}")
    print(f"  {'Macro Recall':<20} {rec:>10.4f}")
    print(f"  {'Macro F1':<20} {f1_m:>10.4f}")
    print(f"  {'FPR (Normal→Atk)':<20} {fpr_normal:>10.4f}")
    print(f"  {'-'*32}")
    for name, val in per_class_f1.items():
        print(f"  {name+' F1':<20} {val:>10.4f}")
    print()

    # ── p_max 统计（用于后续判断校准效果）────────────────────────────────
    print("  p_max 分布统计（后续步骤六用于对比）：")
    for cls_name, stats in baseline["p_max_stats"].items():
        print(f"    {cls_name:8s}: mean={stats['mean']:.3f}  "
              f"median={stats['median']:.3f}  "
              f"p10={stats['p10']:.3f}  p90={stats['p90']:.3f}")

    return baseline


# ─────────────────────────────────────────────────────────────────────────────
# 4.  主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  Step 3 & 4 — LightGBM 训练与封闭集基线记录")
    print("="*60)

    Train, Val_known, feat_cols = load_data()
    model, feat_cols            = train_lgbm(Train, Val_known, feat_cols)
    baseline                    = record_baseline(model, Val_known, feat_cols)

    print("\n" + "="*60)
    print("  ✓ Step 3 & 4 完成！")
    print(f"  模型文件 : models/lgbm_base.pkl")
    print(f"  基线结果 : results/step4_baseline.json")
    print(f"  可视化   : figures/step4_confusion_base.png")
    print(f"             figures/step4_pmax_dist.png")
    print()
    print(f"  封闭集 Macro F1 = {baseline['macro_f1']:.4f}  "
          f"FPR = {baseline['fpr_normal']:.4f}")
    print()
    print("  下一步：运行 step5_feature_selection.py")
    print("="*60)


if __name__ == "__main__":
    main()
