"""2차 발표용 데모 그림을 실제 DROID 데이터로 만든다 (before / after).

입력: preprocess.py가 만든 derived/episodes.csv, derived/frames_<task>.npz
출력 (figures/): demoA_barcode_<tag>.png, demoB_bundle_<tag>.png, demoC_compare_<tag>.png,
                 demoC2_matrix_<tag>.png, summary_<tag>.txt   (+ derived/<tag>_metrics.csv)

  A. 왜 나쁜가 (문제 1)   정지 비율 상위 10% 삭제 후보 → Episode barcode로 원인 구분
                          (움직이기 전·끝난 뒤 '대기'인지, 작업 중 '정지'인지)
  B. 어떤 방식이 있나      원래 좌표의 3D 궤적 → 잡는 지점에 맞춰 정렬한 접근 방식별 small multiples
  C. 무엇을 잃나 (문제 2)  경로 효율 하위 30% 자동 삭제의 점수 분포 → 접근 방식·수집 장소별로 남는 비율
  C2. (예비 슬라이드)       단일 점수 4가지 × 그룹별 남는 비율

실행: python make_demos.py            (기본: 서랍 열기 episode, 접근 방식 군집 k=3)
필요 패키지: numpy, pandas, matplotlib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib import font_manager                 # noqa: E402
from matplotlib.colors import ListedColormap, LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch                # noqa: E402

import droid_metrics as dm                          # noqa: E402

HERE = Path(__file__).resolve().parent
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NEUTRAL, PALE = "#eeede9", "#f6b08c"     # 이동(배경), 대기(옅은 주황: 정지지만 문제 아님) — 색각 이상 시뮬레이션 포함 ΔE ≥ 14 확인
MUTED, REF = "#b9b8b3", "#8e8d88"


def pick_font():
    """한글이 나오는 글꼴을 고른다. 없으면 영어 라벨을 쓴다."""
    have = sorted({f.name for f in font_manager.fontManager.ttflist})
    prefer = ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "AppleGothic", "Noto Sans KR"]
    prefer += [n for n in have if "Sans CJK" in n] + [n for n in have if "Serif CJK" in n] + ["Droid Sans Fallback"]
    for name in prefer:
        if name in have:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def style(ax, title):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=2)


def source_line(fig, L, n, y=-0.02):
    fig.text(0.99, y, L["source"].format(n=n), ha="right", fontsize=8, color=INK2)


def load(derived: Path, task: str):
    ep = pd.read_csv(derived / "episodes.csv")
    with np.load(derived / f"frames_{task}.npz") as z:      # 배열을 한 번씩만 읽는다 (npz는 접근할 때마다 압축을 풂)
        arr = {k: z[k] for k in ("episode_index", "offsets", "xyz", "rpy", "grip", "t")}
    off = arr["offsets"]
    frames = {}
    for i, eid in enumerate(arr["episode_index"]):
        a, b = off[i], off[i + 1]
        frames[int(eid)] = dict(xyz=arr["xyz"][a:b].astype(float), rpy=arr["rpy"][a:b].astype(float),
                                grip=arr["grip"][a:b].astype(float), t=arr["t"][a:b].astype(float))
    return ep, frames


def mask_sites(rec, ep):
    """주소처럼 보이는 수집 장소 이름은 웹 탐색기와 같은 '비공개 장소 n'으로 표시한다 (번호는 전체 데이터 기준).
    반환: {표시 이름: 원래 이름}."""
    names = ep["building"].fillna("(미상)").astype(str) if "building" in ep else []
    mapping = dm.masked_site_names(names)
    for r in rec:
        r["site"] = mapping.get(r["site"], r["site"])
    return {v: k for k, v in mapping.items() if any(r["site"] == v for r in rec)}


OPEN_DRAWER = r"^\W*(?:please\s+)?open\b[^,.;]*\bdrawers?\b"
COMPOUND = r"\b(?:close|put|place|pick|take|remove|grab|push|insert|move)\b"


def select_episodes(ep, select_regex, exclude_regex):
    """세 지시문 중 하나라도 select에 맞고, 어느 지시문에도 exclude 동사가 없는 episode만 고른다."""
    cols = [c for c in ("instruction", "instruction_2", "instruction_3") if c in ep]
    low = ep[cols].fillna("").astype(str).apply(lambda c: c.str.lower())
    inc = low.apply(lambda c: c.str.contains(select_regex, regex=True)).any(axis=1)
    exc = low.apply(lambda c: c.str.contains(exclude_regex, regex=True)).any(axis=1) if exclude_regex else False
    return ep[inc & ~exc]


def analyse(ep, frames, p, only_success=True, min_s=2.0, max_s=90.0,
            select_regex=OPEN_DRAWER, exclude_regex=COMPOUND):
    sel = ep[ep["target"] == True].copy()                       # noqa: E712
    sel = select_episodes(sel, select_regex, exclude_regex)
    if only_success and "success" in sel and sel["success"].notna().any():
        sel = sel[sel["success"] == True]                       # noqa: E712
    sel = sel[(sel["duration_s"] >= min_s) & (sel["duration_s"] <= max_s)]
    sel = sel[sel["episode_index"].isin(frames.keys())]
    site = sel.set_index("episode_index")["building"] if "building" in sel else None
    rec = []
    for eid in sel["episode_index"]:
        f = frames[int(eid)]
        states, v, closed, idle = dm.frame_states(f["xyz"], f["rpy"], f["grip"], f["t"], p)
        standby, _, _ = dm.split_idle(idle, f["xyz"])
        states = states.copy()
        states[standby & (states == dm.IDLE)] = dm.STANDBY    # 잡고 있는 동안은 계속 '닫힘'
        m = dm.episode_metrics(f["xyz"], f["rpy"], f["grip"], f["t"], p)
        al = dm.align_episode(f["xyz"], closed, allow_contact=True)
        ang = dm.approach_angle(f["xyz"], al["grasp_idx"]) if al else np.nan
        s = site.get(int(eid)) if site is not None else None
        rec.append(dict(episode_index=int(eid), states=states, speed=v, aligned=al, angle=ang,
                        site=str(s) if isinstance(s, str) and s else "(미상)", **m))
    return sel, rec


# ---------------------------------------------------------------- A
def fig_A(rec, L, out, top_frac=0.10, hes_min=1.0):
    ir = np.array([r["idle_ratio"] for r in rec])
    cut = float(np.quantile(ir, 1 - top_frac))
    flagged = [r for r in rec if r["idle_ratio"] >= cut]
    standby_type = sorted([r for r in flagged if r["hesitation_s"] < hes_min], key=lambda r: -r["idle_ratio"])
    hes_type = sorted([r for r in flagged if r["hesitation_s"] >= hes_min], key=lambda r: -r["idle_ratio"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.8), facecolor=SURF,
                                   gridspec_kw=dict(width_ratios=[1, 1.85], wspace=0.16))
    # Before: 점수 분포와 잘라낸 꼬리
    w = 0.01
    bins = np.arange(cut - w * np.ceil(cut / w), ir.max() + 2 * w, w)
    ax0.hist(ir[ir < cut] * 100, bins=bins * 100, color=MUTED, edgecolor=SURF, linewidth=0.6)
    ax0.hist(ir[ir >= cut] * 100, bins=bins * 100, color=INK, edgecolor=SURF, linewidth=0.6)
    style(ax0, L["A_before"].format(p=int(round(top_frac * 100)), n=len(flagged)))
    ax0.axvline(cut * 100, color=INK, lw=1, ls=(0, (3, 2)))
    ymax = ax0.get_ylim()[1]
    ax0.text(cut * 100 + 0.8, ymax * 0.62, L["A_cut"].format(n=len(flagged), c=cut * 100), fontsize=9, color=INK, va="top")
    ax0.set_xlabel(L["A_x"], color=INK2, fontsize=9)
    ax0.set_ylabel(L["count"], color=INK2, fontsize=9)

    # After: 같은 삭제 후보를 barcode로 (대기형 / 작업 중 정지형)
    rows = standby_type + [None] + hes_type
    lens = [len(r["states"]) for r in flagged]
    tmax = int(min(max(lens), np.percentile(lens, 95) * 1.15))
    grid = np.full((len(rows), tmax), 4, dtype=np.uint8)            # 4 = 빈칸
    code = {dm.MOVE: 0, dm.IDLE: 1, dm.CLOSED: 2, dm.STANDBY: 3}
    for i, r in enumerate(rows):
        if r is None:
            continue
        s = np.vectorize(code.get)(r["states"][:tmax])
        grid[i, :len(s)] = s
    cmap = ListedColormap([NEUTRAL, ORANGE, BLUE, PALE, SURF])
    style(ax1, L["A_after"].format(n=len(flagged)))
    ax1.imshow(grid, aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest",
               extent=[0, tmax / dm.FPS, len(rows), 0])
    ax1.set_xlabel(L["time"], color=INK2, fontsize=9)
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    n1 = len(standby_type)
    for (y0, y1, txt) in ((0, n1, L["A_g1"].format(n=n1, pct=100 * n1 / len(flagged), h=hes_min)),
                          (n1 + 1, len(rows), L["A_g2"].format(n=len(hes_type), pct=100 * len(hes_type) / len(flagged), h=hes_min))):
        if y1 - y0 < 1:
            continue
        ax1.annotate("", xy=(1.012, y0 + 0.3), xytext=(1.012, y1 - 0.3), xycoords=("axes fraction", "data"),
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
        ax1.text(1.025, (y0 + y1) / 2, txt, transform=ax1.get_yaxis_transform(), va="center", ha="left",
                 fontsize=9, color=INK, linespacing=1.5)
    ax1.legend(handles=[Patch(color=NEUTRAL, label=L["move"]), Patch(color=PALE, label=L["standby"]),
                        Patch(color=ORANGE, label=L["hes"]), Patch(color=BLUE, label=L["closed"])],
               loc="upper left", bbox_to_anchor=(0.0, -0.10), ncol=4, fontsize=8.5, frameon=False)
    fig.text(0.125, -0.07, L["A_note"].format(n=len(flagged), n1=n1, pct=100 * n1 / len(flagged), h=hes_min),
             ha="left", fontsize=9.5, color=INK)
    source_line(fig, L, len(rec), y=-0.11)
    fig.savefig(out, dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    tot = np.array([sum(r["standby_s"] for r in rec), sum(r["hesitation_s"] for r in rec)])
    return dict(idle_cut=cut, flagged=len(flagged), standby_type=n1, hesitation_type=len(hes_type),
                hesitation_min_s=hes_min,
                idle_time_share=dict(standby=round(float(tot[0] / max(tot.sum(), 1e-9)), 3),
                                     hesitation=round(float(tot[1] / max(tot.sum(), 1e-9)), 3)))


# ---------------------------------------------------------------- 접근 방식 그룹
def make_groups(rec, L, k=3, use_last=16, seed=0):
    """잡기가 있는 episode는 접근 경로로 k-means, 잡기가 없는 episode는 별도 그룹."""
    ok = [r for r in rec if r["aligned"] is not None and r["aligned"]["mode"] == "grasp"]
    X = np.stack([r["aligned"]["approach"][-use_last:].ravel() for r in ok])
    scores = {}
    for kk in sorted({2, 3, 4, k}):
        lab_k, _ = dm.kmeans(X, kk, seed=seed)
        scores[kk] = round(dm.silhouette(X, lab_k, seed=seed), 3)
    lab, _ = dm.kmeans(X, k, seed=seed)
    print("k별 silhouette:", scores, "→ 사용한 k =", k)
    stats = []
    for c in range(k):
        rs = [r for r, l in zip(ok, lab) if l == c]
        stats.append((float(np.nanmedian([r["angle"] for r in rs])),
                      float(np.median([r["aligned"]["approach"][0, 2] for r in rs])), len(rs)))
    # 이름 붙이기: 중앙 접근각 < 10° → 아래에서, 나머지 중 시작 높이가 가장 높으면 → 위에서, 나머지 → 앞에서
    names = [None] * k
    for c, (ang, z0, _) in enumerate(stats):
        if ang < 10:
            names[c] = L["type_below"]
    rest = [c for c in range(k) if names[c] is None]
    if len(rest) > 1:
        top = max(rest, key=lambda c: stats[c][1])
        if stats[top][1] > 0.2:
            names[top] = L["type_top"]
    for c in range(k):
        if names[c] is None:
            names[c] = L["type_front"]
    for nm in set(names):                                     # 같은 이름이 둘 이상이면 번호를 붙인다
        idx = [c for c in range(k) if names[c] == nm]
        if len(idx) > 1:
            for j, c in enumerate(sorted(idx, key=lambda c: -stats[c][2])):
                names[c] = f"{nm} {j + 1}"
    order = sorted(range(k), key=lambda c: (names[c] == L["type_below"], -stats[c][2]))
    groups = [(names[c], [r for r, l in zip(ok, lab) if l == c], stats[c][0]) for c in order]
    nog = [r for r in rec if r["n_grasps"] == 0]
    if nog:
        groups.append((L["type_nograsp"], nog, float(np.nanmedian([r["angle"] for r in nog]))))
    for name, rs, _ in groups:
        for r in rs:
            r["group"] = name
    for r in rec:
        r.setdefault("group", "")
    return groups, scores


# ---------------------------------------------------------------- B
def fig_B(rec, frames, groups, k, scores, L, out, seed=0, n_before=300):
    rng = np.random.default_rng(seed)
    total = len(rec)
    fig = plt.figure(figsize=(18.5, 5.0), facecolor=SURF)
    gs = fig.add_gridspec(1, 2 + len(groups), width_ratios=[1.3, 0.22] + [1] * len(groups), wspace=0.10)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.set_facecolor(SURF)
    pick = rng.choice(total, size=min(n_before, total), replace=False)
    ax.set_title(L["B_before"].format(n=len(pick)), loc="left", fontsize=11, color=INK, pad=2)
    for i in pick:
        x = frames[rec[i]["episode_index"]]["xyz"]
        ax.plot(x[:, 0], x[:, 1], x[:, 2], color=BLUE, lw=0.5, alpha=0.3)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.98, 0.98, 0.98, 1))
    ax.tick_params(colors=INK2, labelsize=7)
    ax.set_xlabel("x (m)", fontsize=8, color=INK2); ax.set_ylabel("y (m)", fontsize=8, color=INK2)
    ax.set_zlabel("z (m)", fontsize=8, color=INK2, labelpad=2)
    ax.set_box_aspect(None, zoom=0.86)

    paths = {name: [r["aligned"]["approach"] for r in rs if r["aligned"] is not None] for name, rs, _ in groups}
    allp = np.vstack([np.vstack(v) for v in paths.values() if v])
    xlo, xhi = np.percentile(allp[:, 0], [1, 99.5])
    zlo, zhi = np.percentile(allp[:, 2], [0.5, 99.5])
    meds = {name: np.median(np.stack(v), axis=0) for name, v in paths.items() if v}
    first = None
    for i, (name, rs, ang) in enumerate(groups):
        ax = fig.add_subplot(gs[0, i + 2], sharex=first, sharey=first)
        first = first or ax
        style(ax, L["B_panel"].format(name=name, n=len(rs), pct=100 * len(rs) / total, ang=ang))
        for P in paths[name]:
            ax.plot(P[:, 0], P[:, 2], color=BLUE, lw=0.5, alpha=0.10)
        for other, med in meds.items():
            if other != name:
                ax.plot(med[:, 0], med[:, 2], color=REF, lw=1.0, ls=(0, (3, 2)))
        if name in meds:
            ax.plot(meds[name][:, 0], meds[name][:, 2], color=INK, lw=2.2)
        ax.plot(0, 0, marker="o", color=INK, ms=4, zorder=5)
        ax.set_xlim(xlo - 0.02, xhi + 0.02)
        ax.set_ylim(zlo - 0.02, zhi + 0.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(L["B_x"], color=INK2, fontsize=8.5)
        if i == 0:
            ax.set_ylabel(L["B_z"], color=INK2, fontsize=8.5)
            ax.annotate(L["grasp_point"], (0, 0), xytext=(5, -12), textcoords="offset points", fontsize=8, color=INK2)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    fig.text(0.5, -0.04, L["B_note"].format(k=k, sc=scores.get(k, np.nan), best=max(scores, key=scores.get)),
             ha="center", fontsize=9, color=INK2)
    source_line(fig, L, total, y=-0.10)
    fig.savefig(out, dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    return dict(k=k, silhouette_by_k=scores, groups={name: len(rs) for name, rs, _ in groups},
                median_approach_angle={name: round(a, 1) for name, _, a in groups})


# ---------------------------------------------------------------- C
FILTERS = [("path_efficiency", True), ("duration_s", False), ("jerk_rms", False), ("idle_ratio", False)]


def keep_table(rec, groups, frac=0.30, min_site=30):
    df = pd.DataFrame([dict(episode_index=r["episode_index"], group=r["group"], site=r["site"],
                            **{c: r[c] for c, _ in FILTERS}) for r in rec])
    rng = np.random.default_rng(0)
    for col, low_bad in FILTERS:                 # 나쁜 쪽에서 정확히 frac만큼 지운다 (같은 값은 무작위로 순서를 정함)
        v = df[col].to_numpy(dtype=float)
        key = np.where(np.isnan(v), np.inf, v if low_bad else -v)       # 점수가 없는 시연은 지우지 않음
        order = np.lexsort((rng.random(len(v)), key))
        keep = np.ones(len(v), dtype=bool)
        keep[order[: int(round(frac * np.isfinite(v).sum()))]] = False
        df["keep_" + col] = keep
    rows = [("H", "type")] + [("G", name) for name, _, _ in groups]
    sites = df["site"].value_counts()
    sites = [s for s in sites.index if sites[s] >= min_site and s != "(미상)"]
    if sites:
        rows += [("H", "site")] + [("S", s) for s in sites]
    return df, rows


def _subset(df, kind, name):
    return df[df["group"] == name] if kind == "G" else df[df["site"] == name]


def fig_C(df, rows, L, out, frac=0.30, gap_pp=10.0):
    col = "path_efficiency"
    cut = df.loc[~df["keep_" + col], col].max()                  # 지워진 쪽의 가장 높은 점수 = 기준선
    overall = df["keep_" + col].mean() * 100
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 6.0), facecolor=SURF,
                                   gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.42))
    bins = np.linspace(0, 1, 41)
    drop = ~df["keep_" + col].to_numpy()
    vv = df[col].to_numpy(dtype=float)
    ax0.hist(vv[~drop & np.isfinite(vv)], bins=bins, color=MUTED, edgecolor=SURF, linewidth=0.6)
    ax0.hist(vv[drop], bins=bins, color=INK, edgecolor=SURF, linewidth=0.6)
    ax0.axvline(cut, color=INK, lw=1, ls=(0, (3, 2)))
    n_drop = int((~df["keep_" + col]).sum())
    style(ax0, L["C_before"].format(p=int(round(frac * 100))))
    ymax = ax0.get_ylim()[1]
    ax0.text(cut - 0.02, ymax * 0.96, L["C_cut"].format(d=n_drop, k=len(df) - n_drop, pct=overall),
             fontsize=9, color=INK, ha="right", va="top")
    ax0.set_xlabel(L["C_x"], color=INK2, fontsize=9)
    ax0.set_ylabel(L["count"], color=INK2, fontsize=9)

    style(ax1, L["C_after"].format(p=int(round(frac * 100))))
    y, ticks, labels, hl, lost = 0, [], [], [], []
    for kind, name in rows:
        if kind == "H":
            ax1.text(-1.0, y, L["C_head_" + name], fontsize=9.5, color=INK, fontweight="bold", va="center", ha="right")
            y += 1
            continue
        sub = _subset(df, kind, name)
        kept, n = int(sub["keep_" + col].sum()), len(sub)
        pct = 100 * kept / max(n, 1)
        low = pct <= overall - gap_pp
        ax1.barh(y, pct, height=0.68, color=ORANGE if low else MUTED)
        ax1.text(pct + 1.0, y, f"{pct:.0f}%  ({kept}/{n})", va="center", fontsize=8.5, color=INK, zorder=4,
                 bbox=dict(boxstyle="square,pad=0.12", fc=SURF, ec="none"))
        ticks.append(y); labels.append(name)
        if low:
            hl.append(name)
            lost.append(f"{name} {100 - pct:.0f}%")
        y += 1
    ax1.axvline(overall, color=INK, lw=1, ls=(0, (3, 2)), zorder=3)
    ax1.text(overall, -0.9, L["C_overall"].format(pct=overall), ha="center", fontsize=8.5, color=INK)
    ax1.set_yticks(ticks, labels, fontsize=9, color=INK)
    ax1.set_ylim(y - 0.4, -1.4)
    ax1.set_xlim(0, 118)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel(L["C_keep"], color=INK2, fontsize=9)
    ax1.tick_params(axis="y", length=0)
    fig.text(0.125, -0.06, L["C_note"].format(gap=gap_pp, lost=", ".join(lost) or "-", p=int(round(frac * 100))),
             ha="left", fontsize=9.5, color=INK, linespacing=1.6)
    source_line(fig, L, len(df), y=-0.13)
    fig.savefig(out, dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    return dict(score=col, cut=float(cut), dropped=n_drop, overall_keep_pct=round(overall, 1), highlighted=hl)


def fig_C2(df, rows, L, out, frac=0.30):
    items = [(k, n) for k, n in rows if k != "H"]
    M = np.array([[100 * _subset(df, k, n)["keep_" + c].mean() for c, _ in FILTERS] for k, n in items])
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(items) + 1.3), facecolor=SURF)
    cmap = LinearSegmentedColormap.from_list("keep", ["#b8410f", ORANGE, "#f7d9c9", SURF])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] < 40 else INK)
    n_type = sum(1 for k, _ in items if k == "G")
    if 0 < n_type < len(items):
        ax.axhline(n_type - 0.5, color=SURF, lw=4)
    ax.set_xticks(range(len(FILTERS)), [L["C2_" + c] for c, _ in FILTERS], fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(items)), [f"{n}  ({len(_subset(df, k, n))})" for k, n in items], fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(L["C2_title"].format(p=int(round(frac * 100))), loc="left", fontsize=11, color=INK, pad=34)
    ax.annotate(L["C2_note"].format(p=int(round(frac * 100)), k=100 - int(round(frac * 100)), n=len(df)),
                (0, 0), xycoords="axes fraction", xytext=(0, -14), textcoords="offset points",
                fontsize=8.5, color=INK2, va="top")
    fig.savefig(out, dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    return {f"{n}": dict(zip([c for c, _ in FILTERS], np.round(row, 1).tolist())) for (k, n), row in zip(items, M)}


LABELS = {
    "ko": dict(
        time="시간 (s)", count="시연 수",
        A_before="Before · 정지 비율 상위 {p}% = 삭제 후보 {n}개", A_x="정지 비율 (episode 시간 중 멈춰 있던 비율, %)",
        A_cut="상위 10%\n{n}개 삭제\n(기준 {c:.0f}%)",
        A_after="After · 같은 {n}개를 Episode barcode로 (한 줄 = 시연 하나)",
        A_g1="대기형 {n}개 ({pct:.0f}%)\n작업 중 정지 {h:.0f}초 미만\n→ 앞뒤만 자르면 됨",
        A_g2="작업 중 정지형 {n}개 ({pct:.0f}%)\n작업 중 {h:.0f}초 이상 정지\n→ 영상 확인 후 판단",
        move="이동", standby="움직이기 전·끝난 뒤 대기", hes="작업 중 정지", closed="gripper 닫힘",
        A_note="점수는 '{n}개 삭제'라고만 말하지만, barcode로 보면 {n1}개({pct:.0f}%)는 작업 중 정지가 {h:.0f}초 미만이고 나머지 정지는 움직이기 전·끝난 뒤의 대기예요 → 지우지 않고 앞뒤만 잘라 쓰면 됩니다.",
        B_before="Before · 원래 좌표의 3D 궤적 {n}개", B_panel="{name}\n{n}개 ({pct:.0f}%) · 접근각 {ang:+.0f}°",
        B_x="← 당기는 방향   x (m)", B_z="높이 z (m)", grasp_point="잡는 지점",
        type_front="앞에서 접근", type_top="위에서 내려오기", type_below="아래에서 올려 잡기", type_nograsp="안 잡고 열기",
        B_note=("After · 잡는 지점(안 잡고 연 시연은 가장 멀리 나간 지점)을 원점에, 당기는 방향을 왼쪽에 맞춘 뒤 옆에서 본 궤적. "
                "굵은 선 = 중앙 접근 경로, 회색 점선 = 다른 방식의 중앙 경로, 접근각 = 잡기 직전 10 cm의 하강 각도(−는 아래에서 올라옴).\n"
                "잡은 시연은 접근 경로로 k-means (k={k}, silhouette {sc:.2f}; silhouette 최고는 k={best}이지만 '아래에서 올려 잡기'가 따로 드러나는 k=3 사용), "
                "'안 잡고 열기'는 gripper가 한 번도 닫히지 않은 시연."),
        C_before="Before · 경로 효율 하위 {p}% 자동 삭제", C_x="경로 효율 (기준점 사이 직선 거리 ÷ 실제 경로 길이)",
        C_cut="{d}개 삭제 · {k}개 남김\n(전체 {pct:.0f}% 유지)",
        C_after="After · 같은 삭제를 그룹별로 보면 (남는 비율)", C_head_type="접근 방식", C_head_site="수집 장소",
        C_overall="전체 {pct:.0f}%", C_keep="자동 삭제 후 남는 비율 (%)",
        C_note=("주황 = 전체 평균보다 {gap:.0f}%p 이상 많이 지워지는 그룹 (지워지는 비율: {lost}).\n"
                "점수 분포(왼쪽)만 보면 '하위 {p}%를 지웠다'는 것만 보이고, 어떤 방식·장소가 통째로 사라지는지는 보이지 않아요.\n"
                "경로 효율은 잡는 지점을 기준점으로 계산하므로, 잡지 않고 여는 방식은 구조적으로 점수가 낮게 나옵니다 (점수에 숨은 가정)."),
        C2_title="예비 · 어떤 단일 점수로 지워도 특정 그룹이 크게 사라진다 (각 점수의 나쁜 쪽 {p}% 삭제 후 남는 비율)",
        C2_path_efficiency="경로 효율\n낮은 쪽", C2_duration_s="시연 길이\n긴 쪽", C2_jerk_rms="jerk\n큰 쪽", C2_idle_ratio="정지 비율\n큰 쪽",
        C2_note="각 열마다 전체 {n}개 중 {p}%를 지우므로 평균은 모두 {k}%. 괄호 = 시연 수, 색이 진할수록 많이 지워진 그룹. 주소 형태의 장소 이름은 '비공개 장소 n'으로 바꿈.",
        source="데이터: DROID 1.0.1 · 성공한 '서랍 열기' 시연 {n}개"),
    "en": dict(
        time="time (s)", count="episodes",
        A_before="Before: top {p}% idle ratio = {n} to delete", A_x="idle ratio (% of episode time standing still)",
        A_cut="top 10%\n{n} dropped\n(cut {c:.0f}%)",
        A_after="After: the same {n} as episode barcodes",
        A_g1="standby type {n} ({pct:.0f}%)\nmid-task idle < {h:.0f} s\n-> just trim", A_g2="mid-task idle {n} ({pct:.0f}%)\n>= {h:.0f} s mid-task\n-> inspect",
        move="moving", standby="standby before/after motion", hes="mid-task idle", closed="gripper closed",
        A_note="The score only says 'drop {n}'; the barcode shows {n1} ({pct:.0f}%) have < {h:.0f} s mid-task idle, the rest is standby -> trim instead of delete.",
        B_before="Before: {n} raw 3D trajectories", B_panel="{name}\n{n} ({pct:.0f}%), approach {ang:+.0f} deg",
        B_x="<- pull direction   x (m)", B_z="height z (m)", grasp_point="grasp",
        type_front="front approach", type_top="top-down", type_below="from below", type_nograsp="no grasp",
        B_note="After: aligned at grasp (or farthest reach), pull to the left, side view. k-means k={k} (silhouette {sc:.2f}; best k={best}).",
        C_before="Before: drop bottom {p}% path efficiency", C_x="path efficiency",
        C_cut="{d} dropped, {k} kept\n({pct:.0f}% kept)",
        C_after="After: the same filter by group (kept %)", C_head_type="approach", C_head_site="site",
        C_overall="all {pct:.0f}%", C_keep="kept after filter (%)",
        C_note="Orange = groups losing {gap:.0f}+ pp more than average ({lost}). Path efficiency uses grasp points as anchors, so no-grasp demos score low by construction.",
        C2_title="Backup: every single score erases some group (kept % after dropping worst {p}%)",
        C2_path_efficiency="path eff.\nlow", C2_duration_s="duration\nlong", C2_jerk_rms="jerk\nhigh", C2_idle_ratio="idle\nhigh",
        C2_note="each column drops {p}% of {n}, so the average is {k}%. Address-like site names are masked.",
        source="data: DROID 1.0.1, {n} successful open-drawer episodes"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--derived", default=str(HERE.parent / "derived"))
    ap.add_argument("--figures", default=str(HERE.parent / "figures"))
    ap.add_argument("--task-name", default="drawer", help="preprocess.py의 --task-name (frames_<이름>.npz)")
    ap.add_argument("--select-regex", default=OPEN_DRAWER, help="그림에 쓸 episode를 고르는 정규식 (기본: 서랍 열기만)")
    ap.add_argument("--exclude-regex", default=COMPOUND, help="이 동사가 들어간 복합 task는 제외")
    ap.add_argument("--out-tag", default="open_drawer", help="결과 파일 이름에 붙일 이름")
    ap.add_argument("--include-failures", action="store_true", help="실패 episode도 포함")
    ap.add_argument("--top-frac", type=float, default=0.10, help="A: 정지 비율 상위 몇 %%를 삭제 후보로 볼지")
    ap.add_argument("--hes-min", type=float, default=1.0, help="A: 작업 중 정지가 이 초 이상이면 '작업 중 정지형'")
    ap.add_argument("--auto-frac", type=float, default=0.30, help="C: 각 점수의 나쁜 쪽에서 지울 비율")
    ap.add_argument("--min-site", type=int, default=30, help="C: 시연이 이 개수 이상인 수집 장소만 표시")
    ap.add_argument("--k", type=int, default=3, help="B·C: 잡은 시연의 접근 방식 군집 수")
    ap.add_argument("--show-site-names", action="store_true", help="주소처럼 보이는 장소 이름도 그대로 표시 (기본: '비공개 장소 n')")
    ap.add_argument("--seed", type=int, default=0)
    for key, v in dm.DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=float, default=v)
    a = ap.parse_args()
    p = {key: getattr(a, key) for key in dm.DEFAULTS}
    L = LABELS["ko"] if pick_font() else LABELS["en"]
    derived, figs = Path(a.derived), Path(a.figures)
    figs.mkdir(parents=True, exist_ok=True)

    ep, frames = load(derived, a.task_name)
    sel, rec = analyse(ep, frames, p, only_success=not a.include_failures,
                       select_regex=a.select_regex, exclude_regex=a.exclude_regex)
    print(f"대상 episode {len(rec):,}개로 그림을 만듭니다.")
    masked = {} if a.show_site_names else mask_sites(rec, ep)
    if len(rec) < 20:
        raise SystemExit("대상 episode가 너무 적어요. --select-regex나 --include-failures를 확인해 주세요.")
    tag = a.out_tag
    sA = fig_A(rec, L, figs / f"demoA_barcode_{tag}.png", top_frac=a.top_frac, hes_min=a.hes_min)
    groups, scores = make_groups(rec, L, k=a.k, seed=a.seed)
    sB = fig_B(rec, frames, groups, a.k, scores, L, figs / f"demoB_bundle_{tag}.png", seed=a.seed)
    df, rows = keep_table(rec, groups, frac=a.auto_frac, min_site=a.min_site)
    sC = fig_C(df, rows, L, figs / f"demoC_compare_{tag}.png", frac=a.auto_frac)
    sC2 = fig_C2(df, rows, L, figs / f"demoC2_matrix_{tag}.png", frac=a.auto_frac)

    keys = ("episode_index", "group", "site", "angle", "idle_ratio", "standby_s", "hesitation_s", "n_grasps",
            "path_efficiency", "jerk_rms", "duration_s")
    met = pd.DataFrame([{key: r[key] for key in keys} for r in rec])
    met = met.merge(df[["episode_index"] + [c for c in df if c.startswith("keep_")]], on="episode_index", how="left")
    met = met.merge(sel[["episode_index"] + [c for c in ("instruction", "collector_id", "date") if c in sel]],
                    on="episode_index", how="left")
    met.to_csv(derived / f"{tag}_metrics.csv", index=False, encoding="utf-8-sig")
    summary = dict(task=tag, episodes=len(rec), select_regex=a.select_regex, exclude_regex=a.exclude_regex,
                   params=p, A=sA, B=sB, C=sC, C2_keep_pct=sC2, masked_sites=masked)
    (figs / f"summary_{tag}.txt").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
