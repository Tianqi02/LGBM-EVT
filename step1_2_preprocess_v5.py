"""
Step 1 & 2 — Car-Hacking Dataset: Load, Parse, Clean & Split  (v5)
===================================================================
v4→v5 修改记录（修复 RPM Paradox）：

  ★ 问题根源（v4 的自相矛盾）：
    RPM 同时出现在 Train（前70%参与训练）和
    Val_threshold_proxy（第三段5%充当"代理未知类"），
    模型既见过 RPM 又假装不认识它，阈值扫描结果毫无意义。

  ★ 修复方案：彻底放弃"代理未知类扫T*"的机制，
    改用"目标 FPR 规则"选阈值——这是 OSR 论文中的标准做法：

    旧逻辑（v4，有缺陷）：
      含代理未知类的集合 → 扫 UDR-FPR 曲线 → 选 T*

    新逻辑（v5，学术干净）：
      Val_known（纯已知类）→ 找 FPR ≤ TARGET_FPR 对应的最低阈值 → T*
      Val_threshold_display（含 Gear 前20%）→ 只用于画展示图，不参与T*选取
      Test_B（Gear 后80%）→ 用固定 T* 盲测，报告 UDR

    论文表述："我们在已知类验证集上以 FPR ≤ 5% 为约束选取阈值 T*，
    随后在封存的测试集上盲测，以确保评估过程与未知类数据完全隔离。"

  ★ 子集结构变化：
    删除：Val_threshold_proxy（不再需要）
    保留：Val_threshold_display = 已知类5% + Gear前20%（仅画图）
    新增：TARGET_FPR 配置项（步骤七据此在 Val_known 上选 T*）

  ★ 继承 v3/v4 的所有其他修复：
    - TXT 正则（extra字段）
    - class 标签污染修复（纯正常窗口归 Normal）
    - Normal 下采样（Train/Val_known）
    - Proxy_Train/Proxy_Val/Proxy_Open（步骤五特征筛选，与T*选取无关）
    - --test 快速验证模式
    - 自动检测 Parquet/CSV 格式

依赖：pandas numpy scipy matplotlib tqdm
可选：pip install pyarrow
"""

import argparse, json, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  全局配置
# ─────────────────────────────────────────────────────────────────────────────
RAW_DIR = Path("/Users/xingyejieyi/Desktop/Car-Hacking/Raw/Car-Hacking Dataset")

FILES = {
    "DoS":    RAW_DIR / "DoS_dataset.csv",
    "Fuzzy":  RAW_DIR / "Fuzzy_dataset.csv",
    "Gear":   RAW_DIR / "gear_dataset.csv",
    "Normal": RAW_DIR / "normal_run_data.txt",
    "RPM":    RAW_DIR / "RPM_dataset.csv",
}

OUT_DIR    = Path("data/processed")
FIG_DIR    = Path("figures")
RESULT_DIR = Path("results")

for d in [OUT_DIR, FIG_DIR, RESULT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE   = 20
STEP_SIZE     = 5
GAP_THRESHOLD = 5.0

STD_COLS = ["timestamp","can_id","dlc",
            "data_0","data_1","data_2","data_3",
            "data_4","data_5","data_6","data_7","label"]

LABEL_MAP = {"Normal":0, "DoS":1, "Fuzzy":2, "RPM":3}

# ★ 步骤七阈值选取规则（在 Val_known 上，FPR ≤ 此值对应的最低阈值）
TARGET_FPR = 0.05   # 5%，可调

# Normal 下采样（Train/Val_known）
MAX_NORMAL_RATIO = 1.5
RANDOM_SEED      = 42

# 代理未知类（步骤五特征筛选专用，与T*选取无关）
PROXY_UNKNOWN_CLASS = "RPM"
PROXY_KNOWN_CLASSES = [c for c in ["Normal","DoS","Fuzzy","RPM"]
                       if c != PROXY_UNKNOWN_CLASS]
FULL_KNOWN_CLASSES  = ["Normal","DoS","Fuzzy","RPM"]

# ─────────────────────────────────────────────────────────────────────────────
# 自动检测保存格式
# ─────────────────────────────────────────────────────────────────────────────
try:
    import pyarrow          # noqa: F401
    SAVE_FORMAT = "parquet"
    print("[依赖] pyarrow 可用 → Parquet 格式（推荐）")
except ImportError:
    try:
        import fastparquet   # noqa: F401
        SAVE_FORMAT = "parquet"
        print("[依赖] fastparquet 可用 → Parquet 格式")
    except ImportError:
        SAVE_FORMAT = "csv"
        print("[依赖] 未检测到 pyarrow/fastparquet → CSV 格式")
        print("       如需 Parquet：pip install pyarrow")


def save_df(df: pd.DataFrame, stem: Path) -> Path:
    if SAVE_FORMAT == "parquet":
        p = stem.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = stem.with_suffix(".csv")
        df.to_csv(p, index=False)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# 1.  文件解析
# ─────────────────────────────────────────────────────────────────────────────

def _safe_hex_to_int(series: pd.Series) -> pd.Series:
    def convert(val):
        if pd.isna(val): return -1
        s = str(val).strip().lower().replace("0x", "")
        try:    return int(s, 16)
        except:
            try:    return int(s)
            except: return -1
    return series.map(convert).astype(int)


def load_csv(path: Path, class_name: str,
             max_rows: int = None) -> pd.DataFrame:
    print(f"\n[CSV] {class_name}: {path.name}"
          + (f"（前{max_rows:,}行）" if max_rows else ""))
    df_raw = pd.read_csv(path, header=None, sep=",", engine="python",
                         on_bad_lines="skip", nrows=max_rows)
    print(f"  原始 shape: {df_raw.shape}")

    label_col_idx = None
    for idx in range(df_raw.shape[1]):
        vals = df_raw.iloc[:, idx].dropna().astype(str).str.strip().unique()
        if set(vals).issubset({"T", "R"}):
            label_col_idx = idx
            break
    if label_col_idx is None:
        raise ValueError(f"{class_name}: 找不到标签列（T/R）")

    n_cols       = df_raw.shape[1]
    ts_col       = df_raw.iloc[:, 0]
    can_id_col   = df_raw.iloc[:, 1]
    dlc_col      = df_raw.iloc[:, 2]
    label_series = df_raw.iloc[:, label_col_idx].astype(str).str.strip()
    used         = {0, 1, 2, label_col_idx}
    d_idxs       = [i for i in range(n_cols) if i not in used]
    data_cols    = []
    for i in range(8):
        data_cols.append(df_raw.iloc[:, d_idxs[i]] if i < len(d_idxs)
                         else pd.Series([np.nan] * len(df_raw)))

    df = pd.DataFrame({
        "timestamp": pd.to_numeric(ts_col, errors="coerce"),
        "can_id":    _safe_hex_to_int(can_id_col),
        "dlc":       pd.to_numeric(dlc_col, errors="coerce"),
        **{f"data_{i}": pd.to_numeric(data_cols[i], errors="coerce")
           for i in range(8)},
        "label": label_series,
    })
    df = df.dropna(subset=["timestamp", "can_id"]).reset_index(drop=True)
    df["class"] = class_name
    n_T = (df["label"] == "T").sum()
    n_R = (df["label"] == "R").sum()
    print(f"  → shape={df.shape}  T={n_T:,}  R={n_R:,}")
    return df


_TXT_PATTERN = re.compile(
    r"(?:Timestamp[:\s]+)?"
    r"(?P<ts>\d+\.\d+)"
    r"\s+"
    r"(?:ID[:\s]+)?"
    r"(?P<can_id>[0-9a-fA-F]{1,8})"
    r"\s+"
    r"(?:[0-9a-fA-F]{1,4}\s+)?"       # 可选 extra 字段（如 "000"）
    r"(?:DLC[:\s]+)?"
    r"(?P<dlc>\d)"
    r"\s+"
    r"(?P<data>(?:[0-9a-fA-F]{2}\s*){0,8})"
    r"\s*"
    r"(?P<flag>[TR])?",
    re.IGNORECASE
)


def load_txt(path: Path, class_name: str = "Normal",
             max_rows: int = None) -> pd.DataFrame:
    print(f"\n[TXT] {class_name}: {path.name}"
          + (f"（前{max_rows:,}行）" if max_rows else ""))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        sample = [next(f).rstrip() for _ in range(3)]
    print("  前3行：")
    for l in sample:
        print(f"    {l[:100]}")

    records, skipped = [], 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if max_rows and lineno > max_rows: break
            line = line.strip()
            if not line or line.startswith("#"): continue
            m = _TXT_PATTERN.match(line)
            if not m:
                skipped += 1
                if skipped <= 2:
                    print(f"  [WARN] 行{lineno}: {line[:80]}")
                continue
            ts     = float(m.group("ts"))
            can_id = int(m.group("can_id"), 16)
            dlc    = int(m.group("dlc"))
            flag   = (m.group("flag") or "R").upper()
            raw_d  = m.group("data").split()
            dv = []
            for i in range(8):
                if i < len(raw_d):
                    try:    dv.append(int(raw_d[i], 16))
                    except: dv.append(np.nan)
                else:       dv.append(np.nan)
            records.append([ts, can_id, dlc] + dv + [flag])

    if not records:
        print(f"  [FATAL] 解析为空（跳过{skipped}行）")
        return pd.DataFrame(columns=STD_COLS + ["class"])

    df = pd.DataFrame(records, columns=STD_COLS)
    df["class"] = class_name
    if skipped > 2:
        print(f"  [WARN] 共跳过 {skipped} 行")
    print(f"  → 解析成功 {len(df):,} 行")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Gap 截断
# ─────────────────────────────────────────────────────────────────────────────

def truncate_at_gap(df: pd.DataFrame,
                    gap_threshold: float = GAP_THRESHOLD,
                    class_name: str = "") -> pd.DataFrame:
    if len(df) == 0:
        return df
    df = df.sort_values("timestamp").reset_index(drop=True)
    diffs         = df["timestamp"].diff()
    gap_positions = diffs[diffs > gap_threshold].index.tolist()

    if not gap_positions:
        print(f"  [{class_name}] 无跳跃，保留全部 {len(df):,} 帧")
        return df

    boundaries = [0] + gap_positions + [len(df)]
    segments   = [df.iloc[boundaries[i]:boundaries[i+1]]
                  for i in range(len(boundaries) - 1)]
    print(f"  [{class_name}] {len(gap_positions)} 处跳跃：")
    for idx, seg in enumerate(segments):
        print(f"    段{idx}: {len(seg):>8,} 帧  "
              f"[{seg['timestamp'].iloc[0]:.3f}, "
              f"{seg['timestamp'].iloc[-1]:.3f}]")
    best   = max(range(len(segments)), key=lambda i: len(segments[i]))
    result = segments[best].reset_index(drop=True)
    print(f"  → 保留段{best}（{len(result):,} 帧）")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3.  特征提取
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(df: pd.DataFrame,
                     window: int = WINDOW_SIZE,
                     step:   int = STEP_SIZE) -> pd.DataFrame:
    n = len(df)
    if n < window:
        raise ValueError(f"数据长度 {n} < 窗口 {window}")

    timestamps = df["timestamp"].values
    dlc_vals   = df["dlc"].values.astype(float)
    can_ids    = df["can_id"].values.astype(float)
    data_mat   = df[[f"data_{i}" for i in range(8)]].values.astype(float)
    labels     = df["label"].values
    classes    = df["class"].values

    records = []
    for start in tqdm(range(0, n - window + 1, step),
                      desc=f"  [{classes[0]}]", leave=False):
        end   = start + window
        w_ts  = timestamps[start:end]
        w_dlc = dlc_vals[start:end]
        w_ids = can_ids[start:end]
        w_dat = data_mat[start:end]
        w_lbl = labels[start:end]

        inter   = np.diff(w_ts)
        ia_mean = float(np.nanmean(inter)) if len(inter) > 0 else 0.0
        ia_std  = float(np.nanstd(inter))  if len(inter) > 0 else 0.0

        valid_ids        = w_ids[~np.isnan(w_ids)]
        unique_ids, cnts = np.unique(valid_ids, return_counts=True)
        probs            = cnts / cnts.sum()
        entropy          = float(-np.sum(probs * np.log2(probs + 1e-12)))
        id_uniqueness    = len(unique_ids) / window

        feat = {
            "mean_dlc":           float(np.nanmean(w_dlc)),
            **{f"data_{i}_mean":  float(np.nanmean(w_dat[:, i])) for i in range(8)},
            **{f"data_{i}_std":   float(np.nanstd(w_dat[:, i]))  for i in range(8)},
            "entropy":            entropy,
            "id_uniqueness":      id_uniqueness,
            "inter_arrival_mean": ia_mean,
            "inter_arrival_std":  ia_std,
        }
        has_attack    = "T" in w_lbl
        feat["label"] = 1 if has_attack else 0
        # ★ 纯正常窗口归 Normal，不继承文件类名
        feat["class"] = classes[start] if has_attack else "Normal"
        feat["window_start_ts"] = float(w_ts[0])
        records.append(feat)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Normal 下采样
# ─────────────────────────────────────────────────────────────────────────────

def downsample_normal(df: pd.DataFrame,
                      ratio: float = MAX_NORMAL_RATIO,
                      seed:  int   = RANDOM_SEED) -> pd.DataFrame:
    """
    Train/Val_known 专用：对 class='Normal' 随机下采样。
    上限 = max(其他各类样本数) × ratio。
    不对 Val_threshold_display 或 Test 系列做下采样。
    """
    normal_mask = df["class"] == "Normal"
    normal_df   = df[normal_mask]
    non_normal  = df[~normal_mask]
    if len(non_normal) == 0:
        return df

    max_other = non_normal.groupby("class").size().max()
    cap       = int(max_other * ratio)
    if len(normal_df) <= cap:
        print(f"    Normal({len(normal_df):,}) ≤ cap({cap:,})，无需下采样")
        return df

    sampled = normal_df.sample(n=cap, random_state=seed)
    result  = pd.concat([non_normal, sampled], ignore_index=True)
    result  = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"    Normal 下采样: {len(normal_df):,} → {cap:,}  "
          f"（上限 = 最大攻击类 {max_other:,} × {ratio}）")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 5.  主流程
# ─────────────────────────────────────────────────────────────────────────────

def main(test_mode: bool = False):
    max_rows = 50_000 if test_mode else None

    print("=" * 70)
    if test_mode:
        print("  ★ 快速验证模式（每类仅读 50,000 帧，秒级完成）")
        print("  验证通过后请用 --full 跑完整流程")
    else:
        print("  Step 1 & 2 — Car-Hacking 预处理与特征提取（v5 完整模式）")
    print("=" * 70)

    # ── 加载 ──────────────────────────────────────────────────────────────────
    raw_dfs = {}
    for cls, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        raw_dfs[cls] = (load_txt(path, cls, max_rows)
                        if path.suffix.lower() == ".txt"
                        else load_csv(path, cls, max_rows))

    if len(raw_dfs["Normal"]) == 0:
        print("\n[FATAL] normal_run_data.txt 解析失败，停止。")
        return

    # ── Gap 截断 ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 50 + "\n  Gap 截断\n" + "─" * 50)
    clean_dfs = {cls: truncate_at_gap(df, GAP_THRESHOLD, cls)
                 for cls, df in raw_dfs.items()}

    # ── 统计 ──────────────────────────────────────────────────────────────────
    summary = {}
    for name, df in clean_dfs.items():
        dur = float(df["timestamp"].max() - df["timestamp"].min()) \
              if len(df) > 1 else 0
        summary[name] = {
            "n_frames":     int(len(df)),
            "n_attack":     int((df["label"] == "T").sum()),
            "duration_s":   dur,
            "n_unique_ids": int(df["can_id"].nunique()),
        }
    print("\n  各类清洗后统计：")
    for name, s in summary.items():
        print(f"  {name:8s}: {s['n_frames']:>9,} 帧 | "
              f"攻击={s['n_attack']:>8,} | 时长={s['duration_s']:.1f}s")
    with open(RESULT_DIR / "step1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 分布图
    fig, ax = plt.subplots(figsize=(8, 4))
    names  = list(summary.keys())
    counts = [summary[n]["n_frames"] for n in names]
    colors = ["#4878cf", "#d65f5f", "#e09f3e", "#6acc65", "#b47cc7"]
    bars   = ax.bar(names, counts, color=colors, edgecolor="white",
                    linewidth=1.2)
    mx = max(counts) if max(counts) > 0 else 1
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + mx * 0.01,
                f"{val:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Car-Hacking Dataset — 各类帧数（Gap截断后）", fontsize=12)
    ax.set_ylabel("帧数")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step1_class_dist.png", dpi=150)
    plt.close()

    # ── 特征提取 ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print(f"  Step 2.1 — 特征提取（W={WINDOW_SIZE}, S={STEP_SIZE}）")
    print("─" * 50)

    feat_dfs = {}
    for cls, df in clean_dfs.items():
        if len(df) == 0:
            print(f"  [跳过] {cls}: 空")
            feat_dfs[cls] = pd.DataFrame()
            continue
        print(f"\n  处理: {cls}")
        fdf = extract_features(df, WINDOW_SIZE, STEP_SIZE)
        feat_dfs[cls] = fdf
        n_atk = fdf["label"].sum()
        n_rel = (fdf["class"] == "Normal").sum() if cls != "Normal" else 0
        print(f"  → {cls}: {len(fdf):,} 窗口 | "
              f"攻击={n_atk:,} | 正常={len(fdf)-n_atk:,}"
              + (f" | 重标Normal={n_rel:,}" if cls != "Normal" else ""))

    for cls in FULL_KNOWN_CLASSES:
        if len(feat_dfs.get(cls, pd.DataFrame())) == 0:
            print(f"\n[FATAL] {cls} 特征提取为空，停止。")
            return

    feature_cols = [c for c in feat_dfs["Normal"].columns
                    if c not in ("label", "class", "window_start_ts")]
    print(f"\n  特征维度: {len(feature_cols)}")
    print(f"  特征列表: {feature_cols}")
    with open("data/selected_features.json", "w") as f:
        json.dump({"all_features": feature_cols}, f, indent=2)

    # ── 数据集划分 ────────────────────────────────────────────────────────────
    print("\n" + "─" * 50 + "\n  Step 2.2 — 数据集划分\n" + "─" * 50)

    def split_known(fdf):
        n = len(fdf)
        i70, i80, i85 = int(n * .70), int(n * .80), int(n * .85)
        return (fdf.iloc[:i70],
                fdf.iloc[i70:i80],
                fdf.iloc[i80:i85],
                fdf.iloc[i85:])

    train_p, val_k_p, val_t_p, test_a_p = [], [], [], []
    for cls in FULL_KNOWN_CLASSES:
        t, v, vt, ta = split_known(feat_dfs[cls])
        train_p.append(t)
        val_k_p.append(v)
        val_t_p.append(vt)
        test_a_p.append(ta)

    # Gear 划分：前20%仅用于展示图，后80%封存为盲测集
    gear_df      = feat_dfs["Gear"]
    i20g         = int(len(gear_df) * .20)
    gear_display = gear_df.iloc[:i20g]       # 前20%：仅用于画展示图
    gear_test_b  = gear_df.iloc[i20g:]       # 后80%：完全封存，盲测专用

    # ── 主子集 ────────────────────────────────────────────────────────────────
    Train     = pd.concat(train_p,  ignore_index=True)
    Val_known = pd.concat(val_k_p,  ignore_index=True)
    Test_A    = pd.concat(test_a_p, ignore_index=True)
    Test_B    = gear_test_b.reset_index(drop=True)

    # ★ v5 核心：Val_threshold 只有一个，含 Gear 前20%，仅用于画图
    #   T* 选取不依赖此集合，而是在 Val_known 上用 FPR 约束选取
    Val_threshold_display = pd.concat(
        val_t_p + [gear_display], ignore_index=True)

    # ── 代理未知类子集（步骤五特征筛选专用，与T*选取完全无关）────────────────
    proxy_t_p, proxy_v_p = [], []
    for cls in PROXY_KNOWN_CLASSES:
        t, v, _, _ = split_known(feat_dfs[cls])
        proxy_t_p.append(t)
        proxy_v_p.append(v)
    Proxy_Train = pd.concat(proxy_t_p, ignore_index=True)
    Proxy_Val   = pd.concat(proxy_v_p, ignore_index=True)
    proxy_unk   = feat_dfs[PROXY_UNKNOWN_CLASS]
    Proxy_Open  = proxy_unk.iloc[:int(len(proxy_unk) * .70)].reset_index(
        drop=True)

    # ── Normal 下采样（仅 Train 和 Val_known）────────────────────────────────
    print("\n  Normal 下采样（Train 和 Val_known）：")
    Train     = downsample_normal(Train,     MAX_NORMAL_RATIO, RANDOM_SEED)
    Val_known = downsample_normal(Val_known, MAX_NORMAL_RATIO, RANDOM_SEED)

    # ── 数值标签编码 ──────────────────────────────────────────────────────────
    for subset in [Train, Val_known, Val_threshold_display, Test_A]:
        subset["label_enc"] = subset["class"].map(
            lambda c: LABEL_MAP.get(c, -1))
    Test_B["label_enc"] = -1

    proxy_label_map = {c: i for i, c in enumerate(PROXY_KNOWN_CLASSES)}
    for subset in [Proxy_Train, Proxy_Val]:
        subset["label_enc"] = subset["class"].map(
            lambda c: proxy_label_map.get(c, -1))
    Proxy_Open["label_enc"] = -1

    # ── 打印统计 ──────────────────────────────────────────────────────────────
    def print_stats(name, df, note=""):
        print(f"\n  {name} ({len(df):,} 样本){note}:")
        for cls, grp in df.groupby("class"):
            print(f"      {cls:8s}: {len(grp):>8,} 窗口")

    for name, df, note in [
        ("Train",                  Train,                 ""),
        ("Val_known",              Val_known,
         "  ★ 步骤七T*选取（FPR约束）"),
        ("Val_threshold_display",  Val_threshold_display,
         "  ★ 步骤七展示图（含Gear，仅画图）"),
        ("Test_A",                 Test_A,                ""),
        ("Test_B",                 Test_B,
         "  ★ 盲测集（Gear，完全封存）"),
        (f"Proxy_Train(无{PROXY_UNKNOWN_CLASS})", Proxy_Train,
         "  步骤五"),
        (f"Proxy_Val(无{PROXY_UNKNOWN_CLASS})",   Proxy_Val,
         "  步骤五"),
        (f"Proxy_Open({PROXY_UNKNOWN_CLASS})",    Proxy_Open,
         "  步骤五"),
    ]:
        print_stats(name, df, note)

    # ── 关键验证 ──────────────────────────────────────────────────────────────
    print("\n  ★ 关键验证")
    checks = [
        ("Train 不含 Gear",
         (Train["class"] == "Gear").sum() == 0),
        ("Val_known 不含 Gear（T*选取集干净）",
         (Val_known["class"] == "Gear").sum() == 0),
        ("Test_B 只含 Gear（盲测集纯净）",
         set(Test_B["class"].unique()).issubset({"Gear", "Normal"})),
        ("Train 中攻击类全为 label=1",
         all(Train[Train["class"] == cls]["label"].min() == 1
             for cls in ["DoS", "Fuzzy", "RPM"])),
        ("Val_threshold_display 含 Gear（展示图有数据）",
         (Val_threshold_display["class"] == "Gear").sum() > 0),
    ]
    all_ok = True
    for desc, result in checks:
        status = "✓" if result else "✗ 异常！"
        print(f"  {status} {desc}")
        if not result:
            all_ok = False

    # Normal 比例验证
    after    = Train.groupby("class").size()
    norm_n   = after.get("Normal", 0)
    max_atk  = max(v for k, v in after.items() if k != "Normal")
    ratio    = norm_n / max_atk
    ratio_ok = ratio <= MAX_NORMAL_RATIO + 0.01
    print(f"  {'✓' if ratio_ok else '✗'} Train Normal/最大攻击类 = "
          f"{ratio:.2f}（目标 ≤ {MAX_NORMAL_RATIO}）")
    if not ratio_ok:
        all_ok = False

    if all_ok:
        print("\n  ✓ 全部验证通过")
    else:
        print("\n  ✗ 存在异常，请检查上方标注的项目")

    # ── 保存 ──────────────────────────────────────────────────────────────────
    suffix = "_test" if test_mode else ""
    print(f"\n  保存（格式={SAVE_FORMAT}，后缀='{suffix}'）...")

    save_pairs = [
        (f"Train{suffix}",                 Train),
        (f"Val_known{suffix}",             Val_known),
        (f"Val_threshold_display{suffix}", Val_threshold_display),
        (f"Test_A{suffix}",                Test_A),
        (f"Test_B{suffix}",                Test_B),
        (f"Proxy_Train{suffix}",           Proxy_Train),
        (f"Proxy_Val{suffix}",             Proxy_Val),
        (f"Proxy_Open{suffix}",            Proxy_Open),
    ]
    for stem_name, df in save_pairs:
        p       = save_df(df, OUT_DIR / stem_name)
        size_mb = p.stat().st_size / 1024 / 1024
        print(f"  → {p.name}  ({len(df):,} 行, {size_mb:.1f} MB)")

    # ── 汇总 JSON ─────────────────────────────────────────────────────────────
    split_summary = {
        name: {
            "n_samples":    int(len(df)),
            "class_counts": {c: int(n) for c, n in
                             df.groupby("class").size().items()},
            "feature_cols": feature_cols,
        }
        for name, df in {
            "Train":                 Train,
            "Val_known":             Val_known,
            "Val_threshold_display": Val_threshold_display,
            "Test_A":                Test_A,
            "Test_B":                Test_B,
            "Proxy_Train":           Proxy_Train,
            "Proxy_Val":             Proxy_Val,
            "Proxy_Open":            Proxy_Open,
        }.items()
    }

    split_summary["design_notes"] = {
        "threshold_selection_method":
            f"步骤七 T* 选取：在 Val_known（纯已知类）上，"
            f"扫描 Weibull P_unknown 阈值，"
            f"取满足 FPR ≤ {TARGET_FPR*100:.0f}% 的最低阈值作为 T*。"
            f"全程不接触任何 Gear 数据。",
        "Val_threshold_display_usage":
            "步骤七展示图：含 Gear 前20%，用于绘制 UDR-FPR 曲线展示方法效果。"
            "不参与 T* 选取。"
            "论文写法：'为直观展示模型对真实未知攻击的检测能力，"
            "我们额外绘制了含真实 Gear 攻击的曲线图（图X），"
            "该图仅用于结果可视化，阈值 T* 的选取不依赖此数据。'",
        "Test_B_usage":
            "盲测集：用固定 T* 直接测试，UDR 结果与 T* 选取过程完全独立。"
            "学术上严格干净。",
        "proxy_config": {
            "proxy_unknown_class": PROXY_UNKNOWN_CLASS,
            "proxy_known_classes": PROXY_KNOWN_CLASSES,
            "usage":               "步骤五特征筛选专用，与T*选取完全无关。",
            "loo_proxy_rule":
                "LOO每轮：proxy = {Fuzzy,RPM} 中第一个 ≠ held_out 的类。"
                "LOO_DoS→Fuzzy；LOO_Fuzzy→RPM；LOO_RPM→Fuzzy。",
        },
        "normal_downsample_ratio": MAX_NORMAL_RATIO,
        "target_fpr_for_threshold": TARGET_FPR,
        "save_format": SAVE_FORMAT,
    }

    json_path = RESULT_DIR / f"step2_split_summary{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2, ensure_ascii=False)
    print(f"\n  → 统计写入 {json_path}")

    # KDE 图（完整模式）
    if not test_mode:
        print("\n  绘制特征 KDE 图...")
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        cmap = {"Normal": "#4878cf", "DoS": "#d65f5f", "Fuzzy": "#e09f3e",
                "RPM": "#6acc65", "Gear": "#b47cc7"}
        for ax, feat in zip(axes.flat, feature_cols[:6]):
            for cls, fdf in feat_dfs.items():
                if len(fdf) == 0: continue
                vals = (fdf[fdf["class"] == cls] if cls != "Normal"
                        else fdf[fdf["class"] == "Normal"])[feat].dropna()
                if len(vals) > 0:
                    vals.plot.kde(ax=ax, label=cls,
                                  color=cmap.get(cls, "gray"),
                                  linewidth=1.5, alpha=0.85)
            ax.set_title(feat, fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=7)
        plt.suptitle("各类特征分布 KDE（修复后 class 标签）",
                     fontsize=12, y=1.01)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "step2_feature_kde.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

    # ── 最终说明 ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    if test_mode:
        print("  ★ 验证模式完成！无报错后请运行：")
        print("    python step1_2_preprocess_v5.py --full")
    else:
        print("  ✓ 完整流程完成！")
        print()
        print("  子集用途速查：")
        print("  步骤三/五 训练       → Train")
        print("  步骤三 早停          → Val_known")
        print("  步骤五 准则一        → Val_known")
        print("  步骤五 准则二        → Proxy_Train / Proxy_Val / Proxy_Open")
        print(f"  步骤七 T* 选取      → Val_known  "
              f"（FPR ≤ {TARGET_FPR*100:.0f}% 约束，不接触 Gear）")
        print("  步骤七 展示图        → Val_threshold_display（含 Gear，仅画图）")
        print("  步骤七 最终报告      → Test_A（已知类）/ Test_B（Gear 盲测）")
        print()
        print("  步骤七阈值选取代码示意（在步骤七脚本中实现）：")
        print("    # 在 Val_known 上扫描阈值，找 FPR ≤ TARGET_FPR 的最低 T*")
        print("    for T in np.arange(0.05, 0.99, 0.01):")
        print("      fpr = (Val_known 中 Normal 样本被判为 Unknown 的比例)")
        print("      if fpr <= TARGET_FPR:")
        print("        T_star = T; break")
        print("    # 然后用 T_star 在 Test_B 上报告 UDR（盲测，一次性）")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true",
                       help="快速验证模式：每类仅读 50,000 帧")
    group.add_argument("--full", action="store_true",
                       help="完整模式（默认）")
    args = parser.parse_args()
    main(test_mode=args.test)