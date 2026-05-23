"""
Step 6 v5 — Weibull EVT 开放集模块（公式修复版）
=================================================
修复记录：
  v1~v4：w_val = exp(-(dist/λ)^κ)  ← survival function，单调性反了
    → dist大时w_val→0，S_unknown→0，未知攻击反而得分低
    → 这是AUROC<0.2的根本原因

  v5：w_val = 1 - exp(-(dist/λ)^κ)  ← Weibull CDF，单调性正确
    → dist=0时w_val=0（已知类中心处，拒绝得分最低）
    → dist→∞时w_val→1（极端离群点，拒绝得分最高）
    → 符合OSR基本逻辑：距离越远越可能是未知类

用法：
  python step6_weibull_v5.py --test   # 每类5000样本，快速验证
  python step6_weibull_v5.py --full   # 完整运行
"""

import argparse, json, pickle, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

DATA_DIR   = Path("data/processed")
MODEL_DIR  = Path("models")
FIG_DIR    = Path("figures");  FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR = Path("results");  RESULT_DIR.mkdir(exist_ok=True)
SRC_DIR    = Path("src");      SRC_DIR.mkdir(exist_ok=True)

LABEL_MAP   = {"Normal": 0, "DoS": 1, "Fuzzy": 2, "RPM": 3}
IDX_TO_NAME = {v: k for k, v in LABEL_MAP.items()}
N_KNOWN     = 4
TAIL_RATIO  = 0.05

# ─────────────────────────────────────────────────────────────────────────────
def _load(name):
    for s in (".parquet", ".csv"):
        p = DATA_DIR / f"{name}{s}"
        if p.exists():
            return pd.read_parquet(p) if s == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"{name} 不存在")


def subsample(df, n_per_class, seed=42):
    parts = []
    for cls in df["class"].unique():
        sub = df[df["class"] == cls]
        parts.append(sub.sample(min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def get_raw_scores(model, X: np.ndarray) -> np.ndarray:
    return model.predict(X, raw_score=True).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# fit_weibull：raw_score空间，极值点拟合
# ─────────────────────────────────────────────────────────────────────────────
def fit_weibull(model, X_train: np.ndarray, y_train: np.ndarray,
                tail_ratio: float = TAIL_RATIO,
                min_n: int = 50) -> dict:
    raw   = get_raw_scores(model, X_train)
    proba = model.predict_proba(X_train)
    n_cls = raw.shape[1]
    params = {}
    for i in range(n_cls):
        mask    = (y_train == i)
        raw_i   = raw[mask]; proba_i = proba[mask]; n_i = len(raw_i)
        mu_raw  = raw_i.mean(axis=0)
        dists   = np.linalg.norm(raw_i - mu_raw, axis=1)
        m       = min(max(min_n, int(n_i * tail_ratio)), n_i)
        extreme = np.sort(dists)[-m:]
        kappa, _, lam = stats.weibull_min.fit(extreme, floc=0)
        params[i] = {
            "kappa":    float(kappa),
            "lambda_":  float(lam),
            "mu_raw":   mu_raw.tolist(),
            "mu_prob":  proba_i.mean(axis=0).tolist(),
            "n_train":  int(n_i),
            "n_tail":   int(m),
            "dist_mean": float(dists.mean()),
            "dist_p95":  float(np.percentile(dists, 95)),
        }
    return params


# ─────────────────────────────────────────────────────────────────────────────
# predict_open_set：★ 使用修复后的CDF
# ─────────────────────────────────────────────────────────────────────────────
def predict_open_set(model, weibull_params: dict,
                     X: np.ndarray,
                     batch_size: int = 10000) -> tuple:
    """
    开放集预测（CDF修复版）。

    核心修复：
      原始：w_val = exp(-(dist/λ)^κ)      ← 1-CDF，dist大→w_val小→拒绝得分低
      修复：w_val = 1 - exp(-(dist/λ)^κ)  ← CDF，dist大→w_val大→拒绝得分高

    公式（修复后，对应Wang et al.精神）：
      S(C_i|x)      = x[i] × (1 - weight × CDF_i)   # 公式4
      S(C_{N+1}|x) += x[i] × weight × CDF_i          # 公式5（修复）

    直觉：
      - 样本在已知类中心附近：CDF≈0，拒绝项小，已知类得分高
      - 样本极端离群：所有CDF≈1，拒绝项大，Unknown得分高
    """
    raw   = get_raw_scores(model, X)
    proba = model.predict_proba(X)
    n, N  = proba.shape
    scores = np.zeros((n, N + 1))

    for start in range(0, n, batch_size):
        end  = min(start + batch_size, n)
        xp   = proba[start:end]          # (b, N)  softmax概率
        xr   = raw[start:end]            # (b, N)  logit

        # 按概率降序排名（向量化）
        order = np.argsort(-xp, axis=1)
        rank  = np.empty_like(order)
        rank[np.arange(end - start)[:, None], order] = np.arange(1, N + 1)

        for i_key, p in weibull_params.items():
            i      = int(i_key)
            mu_raw = np.array(p["mu_raw"])
            lam    = p["lambda_"]; kappa = p["kappa"]

            dist_i = np.linalg.norm(xr - mu_raw, axis=1)          # (b,)

            # ★ 修复：使用 Weibull CDF（而非 survival function）
            exp_v  = np.clip((dist_i / lam) ** kappa
                             if lam > 0 else np.zeros(end - start),
                             0, 700)
            w_val  = 1.0 - np.exp(-exp_v)   # CDF：dist大→w_val→1

            weight = (N - rank[:, i]) / N   # (b,)

            # 公式4：已知类得分（CDF大说明超出边界，得分降低）
            scores[start:end, i] += xp[:, i] * (1.0 - weight * w_val)
            # 公式5：拒绝得分（CDF大说明超出边界，拒绝得分升高）
            scores[start:end, N] += xp[:, i] * weight * w_val

    # Softmax归一化（公式6）
    shifted  = scores - scores.max(axis=1, keepdims=True)
    exp_s    = np.exp(np.clip(shifted, -500, 0))
    P_matrix = exp_s / exp_s.sum(axis=1, keepdims=True)
    return np.argmax(P_matrix, axis=1), P_matrix


def entropy_score(model, X: np.ndarray) -> np.ndarray:
    """归一化预测熵，作为备用未知类得分。"""
    proba = model.predict_proba(X)
    H = -np.sum(proba * np.log(proba + 1e-12), axis=1)
    return H / np.log(proba.shape[1])


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────
def run(test_mode: bool):
    n_sub = 5000 if test_mode else None
    tag   = " [TEST]" if test_mode else ""
    print("=" * 60)
    print(f"  Step 6 v5 — Weibull CDF修复版{tag}")
    print("=" * 60)

    Train       = _load("Train")
    Val_display = _load("Val_threshold_display")
    feat_cols   = json.load(open("data/selected_features.json"))["all_features"]
    with open(MODEL_DIR / "lgbm_final.pkl", "rb") as f:
        model = pickle.load(f)

    if test_mode:
        print(f"\n  ★ 测试模式：每类取 {n_sub} 样本")
        Train       = subsample(Train,       n_sub)
        Val_display = subsample(Val_display, n_sub)

    print(f"  Train      : {len(Train):,}  |  Val_display: {len(Val_display):,}")

    X_train = Train[feat_cols].values
    y_train = Train["label_enc"].values.astype(int)
    X_disp  = Val_display[feat_cols].values

    gear_mask  = (Val_display["class"] == "Gear").values
    known_mask = ~gear_mask
    binary_y   = gear_mask.astype(int)

    # ── 快速健全性检验（test模式专属）────────────────────────────────────
    if test_mode:
        print("\n── 健全性检验：CDF vs Survival 单调性验证 ────────────────")
        # 构造一个从近到远的测试向量序列
        dummy_params = {0: {"kappa": 2.0, "lambda_": 5.0,
                            "mu_raw": [0.0, 0.0, 0.0, 0.0],
                            "mu_prob": [0.25]*4,
                            "n_train": 100, "n_tail": 10}}

        for dist_val in [0.1, 1.0, 5.0, 10.0, 50.0, 500.0]:
            kappa = 2.0; lam = 5.0
            exp_v = (dist_val / lam) ** kappa
            cdf   = 1.0 - np.exp(-exp_v)      # 修复后
            surv  = np.exp(-exp_v)             # 修复前
            print(f"  dist={dist_val:>6.1f}:  "
                  f"CDF(修复后)={cdf:.4f}  "
                  f"survival(修复前)={surv:.4f}")
        print("  → CDF应随dist递增（✓），survival随dist递减（这是原来的错误）")

    # ── Weibull 拟合 ──────────────────────────────────────────────────────
    print(f"\n── Weibull 拟合（tail_ratio={TAIL_RATIO}）────────────────────")
    weibull_params = fit_weibull(model, X_train, y_train, tail_ratio=TAIL_RATIO)
    for i, p in weibull_params.items():
        print(f"  {IDX_TO_NAME[i]:8s}: κ={p['kappa']:.3f}  λ={p['lambda_']:.3f}  "
              f"dist_mean={p['dist_mean']:.2f}  dist_p95={p['dist_p95']:.2f}")

    # ── 三种方案 AUROC 对比 ───────────────────────────────────────────────
    print(f"\n── 三种未知类得分方案 AUROC 对比 ────────────────────────────")
    _, P_evt   = predict_open_set(model, weibull_params, X_disp)
    P_unk_evt  = P_evt[:, N_KNOWN]
    auroc_evt  = roc_auc_score(binary_y, P_unk_evt)

    H_scores   = entropy_score(model, X_disp)
    auroc_h    = roc_auc_score(binary_y, H_scores)

    pmax_disp  = model.predict_proba(X_disp).max(axis=1)
    unc_pmax   = 1.0 - pmax_disp
    auroc_pmax = roc_auc_score(binary_y, unc_pmax)

    print(f"\n  {'方案':<25} {'AUROC':>7}  {'Gear均值':>9}  "
          f"{'已知类均值':>10}  {'方向'}")
    print(f"  {'-'*68}")
    for name, sarr, auroc_val in [
        ("EVT CDF（修复后）",     P_unk_evt,  auroc_evt),
        ("Entropy",               H_scores,   auroc_h),
        ("1 - p_max",             unc_pmax,   auroc_pmax),
    ]:
        g = sarr[gear_mask].mean()
        k = sarr[known_mask].mean()
        d = "✓ Gear>已知" if g > k else "✗ 倒挂"
        print(f"  {name:<25} {auroc_val:>7.4f}  {g:>9.4f}  {k:>10.4f}  {d}")

    best_auroc = max(auroc_evt, auroc_h, auroc_pmax)
    best_name  = ["EVT_CDF", "Entropy", "1-p_max"][
        [auroc_evt, auroc_h, auroc_pmax].index(best_auroc)]
    print(f"\n  ★ 最优方案：{best_name}  AUROC={best_auroc:.4f}")

    if auroc_evt > 0.5:
        print(f"\n  ✓ EVT CDF 方向正确（AUROC={auroc_evt:.4f} > 0.5）")
    else:
        print(f"\n  ⚠ EVT CDF AUROC={auroc_evt:.4f} 仍偏低，详见图表诊断")
        print(f"    这表明 Gear 在 raw_score 空间与已知类重叠较大（数据集特性）")

    # ── Gear 分类诊断 ────────────────────────────────────────────────────
    print(f"\n── Gear 分类诊断 ────────────────────────────────────────────")
    pred_gear  = model.predict_proba(X_disp[gear_mask]).argmax(axis=1)
    total_gear = gear_mask.sum()
    print(f"  Gear 被预测为各已知类的比例：")
    for idx, name in IDX_TO_NAME.items():
        cnt = (pred_gear == idx).sum()
        print(f"    {name:8s}: {cnt:>6,} ({cnt/max(total_gear,1)*100:.1f}%)")

    # ── 可视化 ────────────────────────────────────────────────────────────
    print(f"\n── 可视化 ────────────────────────────────────────────────────")
    colors = {"Normal":"#4878cf","DoS":"#d65f5f",
              "Fuzzy":"#e09f3e","RPM":"#6acc65"}

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 图1~3：三种方案KDE
    for ax, (sname, sarr, sauc) in zip(axes[0], [
        ("EVT CDF P_unknown（修复后）", P_unk_evt, auroc_evt),
        ("Entropy",                     H_scores,  auroc_h),
        ("1 - p_max",                   unc_pmax,  auroc_pmax),
    ]):
        for cls_name, cls_idx in LABEL_MAP.items():
            m = (Val_display["class"] == cls_name).values
            if m.sum() > 1:
                pd.Series(sarr[m]).plot.kde(
                    ax=ax, label=cls_name,
                    color=colors[cls_name], lw=1.8)
        if gear_mask.sum() > 1:
            pd.Series(sarr[gear_mask]).plot.kde(
                ax=ax, label="Gear (unknown)",
                color="#b47cc7", lw=2.5, linestyle="--")
        ax.set_title(f"{sname}\nAUROC={sauc:.4f}", fontsize=10)
        ax.set_xlabel("Score"); ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)

    # 图4：p_max分布（诊断Gear重叠程度）
    ax4 = axes[1][0]
    for cls_name in LABEL_MAP:
        m = (Val_display["class"] == cls_name).values
        if m.sum() > 1:
            pd.Series(pmax_disp[m]).plot.kde(
                ax=ax4, label=cls_name,
                color=colors[cls_name], lw=1.8)
    if gear_mask.sum() > 1:
        pd.Series(pmax_disp[gear_mask]).plot.kde(
            ax=ax4, label="Gear", color="#b47cc7",
            lw=2.5, linestyle="--")
    ax4.set_title("p_max Distribution\n(Gear与Normal重叠程度诊断)", fontsize=10)
    ax4.set_xlabel("p_max"); ax4.legend(fontsize=8)
    ax4.spines[["top","right"]].set_visible(False)

    # 图5：Gear被预测为各类的饼图
    ax5 = axes[1][1]
    pie_v = [(pred_gear == i).sum() for i in range(4)]
    pie_l = [f"{IDX_TO_NAME[i]}\n{v/max(total_gear,1)*100:.0f}%"
             for i, v in enumerate(pie_v)]
    ax5.pie(pie_v, labels=pie_l,
            colors=["#4878cf","#d65f5f","#e09f3e","#6acc65"],
            autopct='%1.0f%%', startangle=90,
            textprops={'fontsize': 10})
    ax5.set_title("Gear → Predicted As\n(closed-set model)", fontsize=10)

    # 图6：AUROC对比条形图
    ax6 = axes[1][2]
    methods = ["EVT CDF\n（修复后）", "Entropy", "1-p_max"]
    aurocs  = [auroc_evt, auroc_h, auroc_pmax]
    bar_c   = ["#2E5090" if v == max(aurocs) else "#AAAAAA" for v in aurocs]
    bars    = ax6.bar(methods, aurocs, color=bar_c,
                      alpha=0.85, edgecolor="white")
    ax6.axhline(0.7, color="red",    linestyle="--", lw=1.5, label="Target=0.70")
    ax6.axhline(0.5, color="orange", linestyle=":",  lw=1.2, label="Random=0.50")
    for bar, val in zip(bars, aurocs):
        ax6.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center",
                 fontsize=11, fontweight="bold")
    ax6.set_ylim(0, 1); ax6.set_ylabel("AUROC"); ax6.legend(fontsize=9)
    ax6.set_title(f"AUROC Comparison\nBest: {best_name}={best_auroc:.3f}",
                  fontsize=10)
    ax6.spines[["top","right"]].set_visible(False)

    suffix = "_test" if test_mode else ""
    plt.suptitle(
        f"Step 6 v5 — Weibull CDF（修复后）{tag}  "
        f"EVT AUROC={auroc_evt:.4f}",
        fontsize=12)
    plt.tight_layout()
    fig_path = FIG_DIR / f"step6_p_unknown_kde{suffix}.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {fig_path}")

    # ── 保存文件 ──────────────────────────────────────────────────────────
    params_path = MODEL_DIR / f"weibull_params{suffix}.json"
    with open(params_path, "w") as f:
        json.dump({str(k): v for k, v in weibull_params.items()}, f, indent=2)
    print(f"  → {params_path}")

    calib = {
        "version": "v5_CDF_fixed",
        "tail_ratio": TAIL_RATIO, "test_mode": test_mode,
        "auroc_evt_cdf":  float(auroc_evt),
        "auroc_entropy":  float(auroc_h),
        "auroc_1_pmax":   float(auroc_pmax),
        "best_method":    best_name,
        "best_auroc":     float(best_auroc),
        "gear_as_normal_pct":
            float((pred_gear == 0).sum() / max(total_gear, 1) * 100),
        "P_unknown_stats": {
            cls_name: {
                "mean":   float(P_unk_evt[
                    (Val_display["class"]==cls_name).values].mean()),
                "median": float(np.median(P_unk_evt[
                    (Val_display["class"]==cls_name).values])),
            }
            for cls_name in list(LABEL_MAP.keys()) + ["Gear"]
            if (Val_display["class"]==cls_name).any()
        }
    }
    calib_path = RESULT_DIR / f"step6_calibration{suffix}.json"
    with open(calib_path, "w") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    print(f"  → {calib_path}")

    # 生成 weibull_module.py（只在完整模式）
    if not test_mode:
        _write_module()
        print(f"  → src/weibull_module.py")

    # ── 汇总 ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if test_mode:
        print("  ★ 测试完成！")
        print(f"  EVT CDF AUROC = {auroc_evt:.4f}  "
              + ("✓ 方向正确" if auroc_evt > 0.5 else "⚠ 方向仍需检查"))
        print()
        print("  如测试结果合理，运行完整版：")
        print("    python step6_weibull_v5.py --full")
    else:
        print("  ✓ Step 6 v5 完成！")
        print(f"  EVT CDF AUROC  = {auroc_evt:.4f}")
        print(f"  Entropy AUROC  = {auroc_h:.4f}")
        print(f"  1-p_max AUROC  = {auroc_pmax:.4f}")
        print(f"  最优方案：{best_name}  AUROC={best_auroc:.4f}")
        print()
        print("  下一步：python step7_evaluation.py")
    print("="*60)


def _write_module():
    """生成 src/weibull_module.py（步骤七~九共用）。"""
    code = '''"""
weibull_module.py v5 — 开放集核心模块（CDF修复版）
===================================================
修复：w_val 使用 Weibull CDF（1 - exp(-(d/λ)^κ)）
      而非 survival function（exp(-(d/λ)^κ)），
      确保距离越大拒绝得分越高。
"""
import json
import numpy as np
from scipy import stats


def get_raw_scores(model, X):
    return model.predict(X, raw_score=True).astype(np.float64)


def fit_weibull(model, X_train, y_train, tail_ratio=0.05, min_n=50):
    raw = get_raw_scores(model, X_train)
    proba = model.predict_proba(X_train)
    n_cls = raw.shape[1]
    params = {}
    for i in range(n_cls):
        mask = (y_train == i)
        raw_i = raw[mask]; proba_i = proba[mask]; n_i = len(raw_i)
        mu_raw = raw_i.mean(axis=0)
        dists = np.linalg.norm(raw_i - mu_raw, axis=1)
        m = min(max(min_n, int(n_i * tail_ratio)), n_i)
        extreme = np.sort(dists)[-m:]
        kappa, _, lam = stats.weibull_min.fit(extreme, floc=0)
        params[i] = {"kappa": float(kappa), "lambda_": float(lam),
                     "mu_raw": mu_raw.tolist(),
                     "mu_prob": proba_i.mean(axis=0).tolist(),
                     "n_train": int(n_i), "n_tail": int(m)}
    return params


def predict_open_set(model, weibull_params, X, batch_size=10000):
    """
    开放集预测（CDF修复版）。
    w_val = 1 - exp(-(dist/λ)^κ)  ← Weibull CDF
    dist大→w_val→1→拒绝得分高，dist小→w_val→0→已知类得分高。
    返回 (labels, P_matrix)，labels中N=Unknown。
    """
    raw = get_raw_scores(model, X)
    proba = model.predict_proba(X)
    n, N = proba.shape
    scores = np.zeros((n, N + 1))
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xp = proba[start:end]; xr = raw[start:end]
        order = np.argsort(-xp, axis=1)
        rank = np.empty_like(order)
        rank[np.arange(end-start)[:, None], order] = np.arange(1, N+1)
        for i_key, p in weibull_params.items():
            i = int(i_key)
            mu = np.array(p["mu_raw"])
            lam = p["lambda_"]; kappa = p["kappa"]
            dist_i = np.linalg.norm(xr - mu, axis=1)
            exp_v = np.clip((dist_i/lam)**kappa if lam > 0 else
                            np.zeros(end-start), 0, 700)
            w_val = 1.0 - np.exp(-exp_v)   # ★ CDF修复
            weight = (N - rank[:, i]) / N
            scores[start:end, i] += xp[:, i] * (1.0 - weight * w_val)
            scores[start:end, N] += xp[:, i] * weight * w_val
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_s = np.exp(np.clip(shifted, -500, 0))
    P_matrix = exp_s / exp_s.sum(axis=1, keepdims=True)
    return np.argmax(P_matrix, axis=1), P_matrix


def entropy_unknown_score(model, X):
    proba = model.predict_proba(X)
    H = -np.sum(proba * np.log(proba + 1e-12), axis=1)
    return H / np.log(proba.shape[1])


def load_weibull_params(json_path="models/weibull_params.json"):
    return {int(k): v for k, v in json.load(open(json_path)).items()}
'''
    with open(Path("src") / "weibull_module.py", "w") as f:
        f.write(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--test", action="store_true",
                   help="快速测试（每类5000样本，含单调性健全性检验）")
    g.add_argument("--full", action="store_true", help="完整模式")
    args = parser.parse_args()
    run(test_mode=args.test)
