"""
Step 5 — 特征工程（双准则筛选）
================================
准则一（已知类性能）：
  用代理分类器（训练在 Proxy_Train，不含RPM）在 Proxy_Val 上
  评估宏平均F1，要求相比全量特征基线下降 ≤ 0.5 个百分点。

准则二（开放集可分离性）★v3代理未知类法：
  代理未知类 = RPM（前70%，即 Proxy_Open）
  在 Proxy_Open 上统计 RPM 样本中 p_max 低于自适应分割点的比例
  （代理可分离率），要求不低于全量特征基线的 80%。
  全程不接触 Gear 数据。

输出：
  data/selected_features.json  — 最终特征集
  models/lgbm_final.pkl        — 用最终特征集重训的完整模型
  results/step5_feature_log.json
  figures/step5_feat_importance.png
  figures/step5_pmax_proxy_final.png

依赖：lightgbm pandas numpy scikit-learn matplotlib
"""

import json, pickle, warnings
from pathlib import Path
from copy import deepcopy
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  配置
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models");   MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR    = Path("figures");  FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR = Path("results");  RESULT_DIR.mkdir(exist_ok=True)

# 代理类别映射（Proxy 三分类：不含RPM）
PROXY_LABEL_MAP  = {"Normal": 0, "DoS": 1, "Fuzzy": 2}
PROXY_NUM_CLASS  = 3
PROXY_CLASS_NAMES = ["Normal", "DoS", "Fuzzy"]

# 准则一：宏平均F1最大允许下降量（百分点）
MAX_F1_DROP = 0.5 / 100

# 准则二：代理可分离率不得低于基线的此比例
MIN_SEP_RATIO = 0.80

# 准则二分割点：
# 由于 p_max 图显示模型极度过度自信（p_max 集中在 0.99~1.00），
# 固定用 0.90 作为分割点几乎毫无区分力（所有样本都"不可分离"）。
# 策略：自动计算基线时 RPM 样本中 p_max 的中位数，
# 以「中位数 - 0.005」作为自适应分割点，确保基线可分离率约为50%，
# 从而让准则二有实际的筛选效果。
# 注：此分割点只用于准则二的相对比较（要求≥基线的80%），
#     不是最终阈值T*，无学术问题。
ADAPTIVE_THRESHOLD = True   # True=自适应，False=固定用FIXED_THRESHOLD
FIXED_THRESHOLD    = 0.999  # 仅在 ADAPTIVE_THRESHOLD=False 时生效

# LightGBM 超参数（与步骤三保持一致）
LGB_PARAMS_PROXY = dict(
    objective             = "multiclass",
    num_class             = PROXY_NUM_CLASS,
    metric                = "multi_logloss",
    num_leaves            = 63,
    max_depth             = 8,
    learning_rate         = 0.05,
    n_estimators          = 500,
    early_stopping_rounds = 30,
    verbose               = -1,
    random_state          = 42,
    n_jobs                = -1,
)

LGB_PARAMS_FULL = dict(
    objective             = "multiclass",
    num_class             = 4,
    metric                = "multi_logloss",
    num_leaves            = 63,
    max_depth             = 8,
    learning_rate         = 0.05,
    n_estimators          = 500,
    early_stopping_rounds = 30,
    verbose               = -1,
    random_state          = 42,
    n_jobs                = -1,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  数据加载
# ─────────────────────────────────────────────────────────────────────────────

def _load(name):
    p_pq  = DATA_DIR / f"{name}.parquet"
    p_csv = DATA_DIR / f"{name}.csv"
    if p_pq.exists():  return pd.read_parquet(p_pq)
    if p_csv.exists(): return pd.read_csv(p_csv)
    raise FileNotFoundError(f"{name}.parquet/.csv 不存在")


def load_data():
    print("加载数据集...")
    Proxy_Train = _load("Proxy_Train")
    Proxy_Val   = _load("Proxy_Val")
    Proxy_Open  = _load("Proxy_Open")   # RPM 前70%，代理未知类
    Train       = _load("Train")        # 完整训练集（步骤五末重训用）
    Val_known   = _load("Val_known")    # 完整已知类验证集（步骤五末重训评估）

    feat_json = Path("data/selected_features.json")
    all_features = (json.load(open(feat_json))["all_features"]
                    if feat_json.exists()
                    else [c for c in Proxy_Train.columns
                          if c not in ("label","class","label_enc","window_start_ts")])

    # 代理分类器的标签：Proxy_Train/Val 的 label_enc 已在步骤二编码为 0/1/2
    # Proxy_Open（RPM）的 label_enc = -1（代理未知类）

    print(f"  Proxy_Train : {len(Proxy_Train):,} 样本  ({', '.join(Proxy_Train['class'].unique())})")
    print(f"  Proxy_Val   : {len(Proxy_Val):,} 样本")
    print(f"  Proxy_Open  : {len(Proxy_Open):,} 样本  "
          f"（RPM {(Proxy_Open['class']=='RPM').sum():,} + Normal {(Proxy_Open['class']=='Normal').sum():,}）")
    print(f"  Train(完整) : {len(Train):,} 样本")
    print(f"  特征维度    : {len(all_features)}")

    return Proxy_Train, Proxy_Val, Proxy_Open, Train, Val_known, all_features

# ─────────────────────────────────────────────────────────────────────────────
# 2.  核心评估函数
# ─────────────────────────────────────────────────────────────────────────────

def train_proxy(Proxy_Train, Proxy_Val, feat_cols):
    """训练代理分类器（三分类：Normal/DoS/Fuzzy）并返回模型。"""
    X_tr = Proxy_Train[feat_cols].values
    y_tr = Proxy_Train["label_enc"].values.astype(int)
    X_vl = Proxy_Val[feat_cols].values
    y_vl = Proxy_Val["label_enc"].values.astype(int)

    model = lgb.LGBMClassifier(**LGB_PARAMS_PROXY)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[lgb.early_stopping(LGB_PARAMS_PROXY["early_stopping_rounds"],
                                      verbose=False),
                   lgb.log_evaluation(period=9999)]
    )
    return model


def compute_f1(model, Proxy_Val, feat_cols):
    """计算代理分类器在 Proxy_Val 上的宏平均F1。"""
    X = Proxy_Val[feat_cols].values
    y = Proxy_Val["label_enc"].values.astype(int)
    return f1_score(y, model.predict(X), average="macro", zero_division=0)


def compute_sep_rate(model, Proxy_Open, feat_cols, threshold):
    """
    计算 Proxy_Open（RPM 前70%）中 RPM 窗口（label_enc=-1，class='RPM'）
    的 p_max 低于 threshold 的比例（代理可分离率）。
    比例越高 = RPM 越像"未知类"= 开放集可分离性越好。
    """
    rpm_mask = Proxy_Open["class"] == "RPM"
    if rpm_mask.sum() == 0:
        return 0.0
    X_rpm  = Proxy_Open[rpm_mask][feat_cols].values
    p_max  = model.predict_proba(X_rpm).max(axis=1)
    return float((p_max < threshold).mean())


def evaluate(model, Proxy_Val, Proxy_Open, feat_cols, threshold):
    """返回 (macro_f1, sep_rate)。"""
    f1  = compute_f1(model, Proxy_Val, feat_cols)
    sep = compute_sep_rate(model, Proxy_Open, feat_cols, threshold)
    return f1, sep


# ─────────────────────────────────────────────────────────────────────────────
# 3.  主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Step 5 — 特征工程（双准则筛选）")
    print("=" * 60)

    (Proxy_Train, Proxy_Val, Proxy_Open,
     Train, Val_known, all_features) = load_data()

    # ── 3.1  基线：全量特征 ───────────────────────────────────────────────
    print("\n── 5.1  全量特征基线 ──────────────────────────────────────")
    print("  训练全量代理模型...")
    base_model = train_proxy(Proxy_Train, Proxy_Val, all_features)

    # 自适应分割点：RPM p_max 中位数 - 0.005
    X_rpm_all  = Proxy_Open[Proxy_Open["class"]=="RPM"][all_features].values
    rpm_pmax   = base_model.predict_proba(X_rpm_all).max(axis=1)
    if ADAPTIVE_THRESHOLD:
        threshold = float(np.percentile(rpm_pmax, 50)) - 0.005
        threshold = max(threshold, 0.90)   # 至少 0.90
        threshold = min(threshold, 0.999)  # 最多 0.999
    else:
        threshold = FIXED_THRESHOLD

    base_f1, base_sep = evaluate(base_model, Proxy_Val, Proxy_Open,
                                  all_features, threshold)
    min_f1  = base_f1  - MAX_F1_DROP
    min_sep = base_sep * MIN_SEP_RATIO

    print(f"\n  全量特征基线（{len(all_features)} 个特征）：")
    print(f"    宏平均F1        : {base_f1:.6f}")
    print(f"    代理可分离率    : {base_sep:.4f}  "
          f"（RPM p_max < {threshold:.4f} 的比例）")
    print(f"\n  筛选约束（以此为准）：")
    print(f"    F1  ≥ {min_f1:.6f}  （基线 - {MAX_F1_DROP*100:.1f}pp）")
    print(f"    Sep ≥ {min_sep:.4f}  （基线 × {MIN_SEP_RATIO:.0%}）")

    # ── 3.2  特征重要性图（用全量基线模型）──────────────────────────────
    print("\n── 5.1  特征重要性分析 ────────────────────────────────────")
    imp_split = dict(zip(all_features, base_model.feature_importances_))

    # gain 重要性需要另训（lgb.Booster 接口）
    dtrain = lgb.Dataset(Proxy_Train[all_features].values,
                         label=Proxy_Train["label_enc"].values)
    dval   = lgb.Dataset(Proxy_Val[all_features].values,
                         label=Proxy_Val["label_enc"].values)
    params_raw = {k: v for k, v in LGB_PARAMS_PROXY.items()
                  if k not in ("n_estimators","early_stopping_rounds",
                               "verbose","random_state","n_jobs")}
    params_raw.update({"verbosity": -1, "seed": 42})
    bst = lgb.train(
        params_raw, dtrain,
        num_boost_round=base_model.best_iteration_ or 100,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False),
                   lgb.log_evaluation(9999)]
    )
    imp_gain = bst.feature_importance(importance_type="gain")
    imp_gain_dict = dict(zip(all_features, imp_gain))

    # 按 gain 排序绘图
    sorted_feats = sorted(all_features, key=lambda f: imp_gain_dict[f], reverse=True)
    gains  = [imp_gain_dict[f] for f in sorted_feats]
    splits = [imp_split[f]     for f in sorted_feats]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, vals, title, color in [
        (axes[0], gains,  "Feature Importance (gain)",  "#2E5090"),
        (axes[1], splits, "Feature Importance (split)", "#C04040"),
    ]:
        ax.barh(sorted_feats[::-1], [v for v in vals][::-1], color=color, alpha=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Importance", fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
        # 标注后20%
        n20 = max(1, int(len(sorted_feats) * 0.2))
        for i, feat in enumerate(sorted_feats[::-1]):
            if feat in sorted_feats[-n20:]:
                ax.get_yticklabels()[i].set_color("red")

    plt.suptitle("Feature Importance — Proxy Classifier (without RPM)\n"
                 "Red labels = bottom 20% candidates", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step5_feat_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → 重要性图: figures/step5_feat_importance.png")

    # 后20%候选删除集
    n20 = max(1, int(len(sorted_feats) * 0.2))
    low_feats = sorted_feats[-n20:]
    print(f"\n  重要性排名后20%（候选删除集，共{len(low_feats)}个）：")
    for f in low_feats:
        print(f"    {f:30s}  gain={imp_gain_dict[f]:.1f}  split={imp_split[f]}")

    # ── 3.3  迭代筛选 ───────────────────────────────────────────────────
    print("\n── 5.2/5.3  双准则迭代筛选 ────────────────────────────────")

    current_feats = list(all_features)
    feature_log   = []
    round_num     = 0

    def try_remove(feats_to_remove, current_feats, log_label):
        """尝试从 current_feats 中删除 feats_to_remove，返回 (ok, new_feats, f1, sep)。"""
        candidate = [f for f in current_feats if f not in feats_to_remove]
        if len(candidate) < 3:
            return False, current_feats, 0.0, 0.0
        m   = train_proxy(Proxy_Train, Proxy_Val, candidate)
        f1, sep = evaluate(m, Proxy_Val, Proxy_Open, candidate, threshold)
        ok  = (f1 >= min_f1) and (sep >= min_sep)
        status = "✓" if ok else "✗"
        reason = ""
        if not ok:
            parts = []
            if f1 < min_f1:   parts.append(f"F1={f1:.4f}<{min_f1:.4f}")
            if sep < min_sep: parts.append(f"Sep={sep:.4f}<{min_sep:.4f}")
            reason = "  (" + ", ".join(parts) + ")"
        print(f"    [{status}] 删除{log_label}: {feats_to_remove}  "
              f"→ F1={f1:.4f}  Sep={sep:.4f}{reason}")
        return ok, candidate, f1, sep

    while True:
        round_num += 1
        print(f"\n  第{round_num}轮（当前特征数: {len(current_feats)}）")

        # 重新计算当前特征集的重要性
        cur_model = train_proxy(Proxy_Train, Proxy_Val, current_feats)
        cur_imp   = dict(zip(current_feats, cur_model.feature_importances_))
        cur_sorted = sorted(current_feats, key=lambda f: cur_imp[f])  # 从小到大

        n20_cur  = max(1, int(len(cur_sorted) * 0.2))
        low_cur  = cur_sorted[:n20_cur]   # 当前最低重要性的20%
        cur_f1   = compute_f1(cur_model, Proxy_Val, current_feats)
        cur_sep  = compute_sep_rate(cur_model, Proxy_Open, current_feats, threshold)
        print(f"  当前 F1={cur_f1:.4f}  Sep={cur_sep:.4f}  "
              f"候选删除集: {low_cur}")

        made_progress = False

        # 先尝试整组删除
        ok, new_feats, new_f1, new_sep = try_remove(low_cur, current_feats, "整组")
        if ok:
            current_feats = new_feats
            feature_log.append({
                "round": round_num, "action": f"删除整组{low_cur}",
                "remaining": len(current_feats),
                "features": current_feats, "f1": new_f1, "sep": new_sep
            })
            made_progress = True
        else:
            # 逐个尝试
            print(f"    整组删除失败，逐个尝试...")
            for feat in low_cur:
                ok, new_feats, new_f1, new_sep = try_remove([feat], current_feats, "单个")
                if ok:
                    current_feats = new_feats
                    feature_log.append({
                        "round": round_num, "action": f"删除单个{feat}",
                        "remaining": len(current_feats),
                        "features": current_feats, "f1": new_f1, "sep": new_sep
                    })
                    made_progress = True
                    print(f"    → 删除 {feat} 成功，当前特征数: {len(current_feats)}")

        # 终止条件
        if not made_progress:
            print(f"\n  终止：本轮无任何可删除特征。")
            break

        if round_num >= 10:
            print(f"\n  终止：达到最大轮次 10。")
            break

    # ── 3.4  最终特征集确认 ──────────────────────────────────────────────
    print("\n── 5.4  最终特征集确认 ─────────────────────────────────────")
    print(f"\n  最终特征数: {len(current_feats)}（原始: {len(all_features)}，"
          f"删除: {len(all_features)-len(current_feats)}）")
    print(f"  最终特征集: {current_feats}")

    removed = [f for f in all_features if f not in current_feats]
    if removed:
        print(f"  已删除特征: {removed}")

    # 用最终特征集在代理数据上做最终评估
    final_proxy_model = train_proxy(Proxy_Train, Proxy_Val, current_feats)
    final_f1  = compute_f1(final_proxy_model, Proxy_Val, current_feats)
    final_sep = compute_sep_rate(final_proxy_model, Proxy_Open,
                                  current_feats, threshold)
    print(f"\n  最终代理模型性能：")
    print(f"    宏平均F1     : {final_f1:.6f}  （基线: {base_f1:.6f}，"
          f"变化: {(final_f1-base_f1)*100:+.4f}pp）")
    print(f"    代理可分离率 : {final_sep:.4f}  （基线: {base_sep:.4f}，"
          f"满足 ≥{min_sep:.4f}? {'✓' if final_sep>=min_sep else '✗'}）")

    # ── 3.5  用最终特征集重训完整四分类模型 ──────────────────────────────
    print("\n── 5.5  重训完整四分类模型（Train，最终特征集）────────────")
    print("  训练中...")
    X_train_full = Train[current_feats].values
    y_train_full = Train["label_enc"].values.astype(int)
    X_val_full   = Val_known[current_feats].values
    y_val_full   = Val_known["label_enc"].values.astype(int)

    final_model = lgb.LGBMClassifier(**LGB_PARAMS_FULL)
    final_model.fit(
        X_train_full, y_train_full,
        eval_set=[(X_val_full, y_val_full)],
        callbacks=[lgb.early_stopping(LGB_PARAMS_FULL["early_stopping_rounds"],
                                       verbose=False),
                   lgb.log_evaluation(period=50)]
    )

    # 验证最终模型在完整已知类验证集上的性能
    y_pred_final = final_model.predict(X_val_full)
    final_full_f1 = f1_score(y_val_full, y_pred_final, average="macro",
                              zero_division=0)
    print(f"\n  最终模型 Val_known 宏平均F1: {final_full_f1:.4f}")

    # 保存
    with open(MODEL_DIR / "lgbm_final.pkl", "wb") as f:
        pickle.dump(final_model, f)
    print(f"  → 模型保存: models/lgbm_final.pkl")

    # ── 3.6  最终特征集的 p_max 分布图（代理验证） ───────────────────────
    print("\n── 5.6  代理验证：最终特征集的 RPM p_max 分布 ─────────────")
    rpm_mask  = Proxy_Open["class"] == "RPM"
    norm_mask = Proxy_Open["class"] == "Normal"
    X_rpm_f   = Proxy_Open[rpm_mask][current_feats].values
    X_norm_f  = Proxy_Open[norm_mask][current_feats].values

    p_rpm  = final_proxy_model.predict_proba(X_rpm_f).max(axis=1)
    p_norm = final_proxy_model.predict_proba(X_norm_f).max(axis=1)

    fig, ax = plt.subplots(figsize=(8, 4))
    pd.Series(p_norm).plot.kde(ax=ax, label="Normal (known)",
                                color="#4878cf", linewidth=2)
    pd.Series(p_rpm).plot.kde(ax=ax, label="RPM (proxy unknown)",
                               color="#e09f3e", linewidth=2, linestyle="--")
    ax.axvline(threshold, color="red", linestyle=":", linewidth=1.5,
               label=f"Threshold={threshold:.4f}")
    ax.set_xlabel("p_max", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("p_max Distribution: Known vs Proxy-Unknown (RPM)\n"
                 f"Final feature set ({len(current_feats)} features)", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim(0.9, 1.005)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step5_pmax_proxy_final.png", dpi=150)
    plt.close()
    print(f"  → p_max分布图: figures/step5_pmax_proxy_final.png")

    # ── 3.7  保存记录 ────────────────────────────────────────────────────
    json.dump({"all_features": current_feats},
              open("data/selected_features.json", "w"), indent=2)

    log_data = {
        "baseline": {
            "n_features": len(all_features),
            "features":   all_features,
            "proxy_f1":   float(base_f1),
            "sep_rate":   float(base_sep),
            "threshold":  float(threshold),
        },
        "constraints": {
            "min_f1":       float(min_f1),
            "min_sep_rate": float(min_sep),
        },
        "iterations": feature_log,
        "final": {
            "n_features":        len(current_feats),
            "features":          current_feats,
            "removed_features":  removed,
            "proxy_f1":          float(final_f1),
            "sep_rate":          float(final_sep),
            "full_model_val_f1": float(final_full_f1),
        }
    }
    with open(RESULT_DIR / "step5_feature_log.json", "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    print(f"  → 筛选日志: results/step5_feature_log.json")

    # ── 汇总 ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  ✓ Step 5 完成！")
    print(f"  特征: {len(all_features)} → {len(current_feats)}  "
          f"（删除 {len(removed)} 个：{removed if removed else '无'}）")
    print(f"  最终模型 Val_known Macro F1 = {final_full_f1:.4f}")
    print(f"  文件：")
    print(f"    data/selected_features.json  — 最终特征列表")
    print(f"    models/lgbm_final.pkl        — 最终四分类模型")
    print(f"    results/step5_feature_log.json")
    print(f"    figures/step5_feat_importance.png")
    print(f"    figures/step5_pmax_proxy_final.png")
    print()
    print("  下一步：运行 step6_weibull.py")
    print("="*60)


if __name__ == "__main__":
    main()
