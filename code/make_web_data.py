"""DROIDScope 웹 탐색기(web/droidscope.html)에 넣을 데이터 파일을 만든다.

입력: derived/episodes.csv, derived/frames_drawer.npz, (있으면) derived/open_drawer_metrics.csv
출력: derived/web_data.json

  - 전체 episode: 지시문에서 뽑은 동사(작업)·물체, 수집 장소(환경), 성공 여부, 품질 지표
  - 'drawer' episode: 프레임별 상태(이동·대기·작업 중 정지·gripper 닫힘)를 run-length로, 잡는 지점에 맞춘 접근 경로
  - 발표 데모 집합(서랍 열기 839개)의 episode 번호

동사·물체는 규칙으로 뽑는다 (첫 동사, 그 뒤 명사구의 마지막 명사). 제안서의 'LLM 추출'로 나중에 바꿀 수 있다.
실행: python make_web_data.py            필요 패키지: numpy, pandas
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import droid_metrics as dm

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 지시문 → (동사, 물체)
FILLER = {"please", "now", "then", "slightly", "gently", "carefully", "just", "also", "robot", "kindly", "quickly",
          "slowly", "first", "next", "finally", "go", "and", "lightly", "fully", "partially", "simply"}
PARTICLE = {"up", "down", "out", "off", "on", "away", "back", "over", "around", "in", "into"}
DET = {"the", "a", "an", "some", "all", "one", "two", "three", "four", "both", "each", "any", "this", "that", "these",
       "those", "its", "it", "them", "of", "his", "her", "their", "my", "your"}
MODIFIER = set("""red blue green yellow orange purple pink black white gray grey brown silver gold golden beige
transparent clear dark light small big large little tiny medium long short tall left right top bottom middle upper
lower front rear first second third fourth other another nearest closest farthest empty full open opened closed single
same new old plastic wooden wood metal metallic steel ceramic stuffed soft hard round square rectangular striped
colorful cardboard rubber fabric folded crumpled whole half remaining rightmost leftmost topmost far near center
central inner outer forward forwards backward backwards upright slightly closer together fully once upside downward
downwards upward upwards sideways apart straight horizontally vertically gently carefully completely partially
halfway bit more further again twice clockwise counterclockwise anticlockwise properly neatly flat aside inward
outward""".split())
STOP = {"in", "on", "into", "onto", "from", "to", "with", "of", "and", "at", "inside", "under", "next", "near", "off",
        "out", "back", "so", "then", "that", "which", "by", "toward", "towards", "until", "for", "behind", "beside",
        "between", "above", "below", "across", "through", "over", "around", "along", "using", "while", "before",
        "after", "up", "down", "away", "there", "here", "it", "as", "is", "onto", "against", "if", "or"}
NO_SINGULAR = {"glass", "grass", "dress", "scissors", "pants", "tongs", "chips", "pliers", "glasses", "clothes",
               "jeans", "shorts", "news", "series", "bus", "lettuce", "gas", "canvas"}
VERB_ALIAS = {"place": "put", "set": "put", "lay": "put", "grab": "pick", "get": "pick", "shift": "move",
              "transfer": "move", "switch": "turn", "clean": "wipe"}
OBJECT_ALIAS = {"plushy": "plushie", "sharpie": "marker", "tap": "faucet", "control": "remote", "maker": "coffee maker",
                "clothe": "clothes", "mugs": "mug"}
COMPOUND = {("coffee", "maker"): "coffee maker", ("remote", "control"): "remote", ("rubber", "band"): "rubber band",
            ("hair", "tie"): "hair tie", ("tea", "bag"): "tea bag", ("paper", "towel"): "paper towel",
            ("tape", "measure"): "tape measure", ("cutting", "board"): "cutting board"}
NO_INSTR, NO_OBJ, OTHER_VERB, OTHER_OBJ = "(지시문 없음)", "(물체 미상)", "기타 동사", "기타 물체"


def singular(w: str) -> str:
    if w in NO_SINGULAR:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def parse_instruction(s: str):
    """'put the red marker in the cup' → ('put', 'marker'). 지시문이 없으면 ('', '')."""
    t = re.sub(r"[^a-z\s]", " ", str(s).lower()).split()
    while t and t[0] in FILLER:
        t = t[1:]
    if not t or t[0] in {"no", "none", "nothing", "n"}:
        return "", ""
    if t[0] == "use" and "to" in t[1:]:                      # 'use the cloth to wipe the table' → wipe, cloth
        j = t.index("to", 1)
        verb, phrase = (t[j + 1] if j + 1 < len(t) else "use"), t[1:j]
    else:
        verb, rest = t[0], t[1:]
        while rest and (rest[0] in PARTICLE or rest[0] in DET):
            rest = rest[1:]
        phrase = []
        for w in rest:
            if w in STOP:
                break
            phrase.append(w)
    words = [w for w in phrase if w not in DET and w not in MODIFIER]
    if not words:
        return VERB_ALIAS.get(verb, verb), ""
    if len(words) >= 2 and (words[-2], words[-1]) in COMPOUND:
        head = COMPOUND[(words[-2], words[-1])]
    else:
        head = singular(words[-1])
    return VERB_ALIAS.get(verb, verb), OBJECT_ALIAS.get(head, head)


# ---------------------------------------------------------------- 장소 이름 가리기
def site_labels(sites: pd.Series, show_names=False):
    mapping = {} if show_names else dm.masked_site_names(sites)
    return {s: mapping.get(s, s) for s in sites.unique()}


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def q(x, scale, dtype, nan_code):
    """실수 → 정수 코드 (NaN은 nan_code, 범위 밖은 잘라냄)."""
    x = np.asarray(x, dtype=float)
    info = np.iinfo(dtype)
    out = np.round(x * scale)
    out = np.clip(out, info.min + (1 if nan_code == info.min else 0), info.max - (1 if nan_code == info.max else 0))
    out[~np.isfinite(x)] = nan_code
    return out.astype(dtype)


# ---------------------------------------------------------------- 프레임에서 뽑는 값 (drawer episode)
def frame_features(npz_path: Path, p=dm.DEFAULTS, n_app=24):
    with np.load(npz_path) as z:
        arr = {k: z[k] for k in ("episode_index", "offsets", "xyz", "rpy", "grip", "t")}
    off, eids = arr["offsets"], arr["episode_index"].astype(np.int64)
    rle_s, rle_n, rle_off = [], [], [0]
    mode = np.zeros(len(eids), np.uint8)
    ang = np.full(len(eids), np.nan)
    sb = np.zeros(len(eids)); hs = np.zeros(len(eids))
    app = np.zeros((len(eids), n_app, 3))
    for i in range(len(eids)):
        a, b = off[i], off[i + 1]
        xyz, rpy = arr["xyz"][a:b].astype(float), arr["rpy"][a:b].astype(float)
        grip, t = arr["grip"][a:b].astype(float), arr["t"][a:b].astype(float)
        if len(xyz) < 5:
            rle_off.append(rle_off[-1])
            continue
        states, v, closed, idle = dm.frame_states(xyz, rpy, grip, t, p)
        standby, hes, _ = dm.split_idle(idle, xyz)
        st = states.copy()
        st[standby & (st == dm.IDLE)] = dm.STANDBY
        sb[i], hs[i] = standby.sum() / dm.FPS, hes.sum() / dm.FPS
        change = np.flatnonzero(np.diff(st)) + 1                    # run-length 부호화
        starts = np.r_[0, change]
        lens = np.diff(np.r_[starts, len(st)])
        while lens.max() > 65535:                                   # uint16에 맞게 긴 run을 나눔
            j = int(np.argmax(lens))
            starts = np.insert(starts, j + 1, starts[j] + 65535)
            lens = np.diff(np.r_[starts, len(st)])
        rle_s.append(st[starts]); rle_n.append(lens)
        rle_off.append(rle_off[-1] + len(starts))
        al = dm.align_episode(xyz, closed, n_approach=n_app, allow_contact=True)
        if al is not None:
            mode[i] = 1 if al["mode"] == "grasp" else 2
            app[i] = al["approach"]
            ang[i] = dm.approach_angle(xyz, al["grasp_idx"])
    return dict(
        eid=eids.astype(np.int32),
        rle_off=np.array(rle_off, np.uint32),
        rle_s=np.concatenate(rle_s).astype(np.uint8) if rle_s else np.zeros(0, np.uint8),
        rle_n=np.concatenate(rle_n).astype(np.uint16) if rle_n else np.zeros(0, np.uint16),
        mode=mode,
        ang=q(ang, 10, np.int16, -32768),
        sb=q(sb, 10, np.uint16, 65535),
        hs=q(hs, 10, np.uint16, 65535),
        app=q(app.reshape(-1), 1000, np.int16, -32768),             # mm
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--derived", default=str(HERE.parent / "derived"))
    ap.add_argument("--task-name", default="drawer")
    ap.add_argument("--min-count", type=int, default=30, help="이보다 적게 나오는 동사·물체는 '기타'로 묶음")
    ap.add_argument("--show-site-names", action="store_true", help="주소처럼 보이는 장소 이름도 그대로 씀")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    derived = Path(a.derived)
    ep = pd.read_csv(derived / "episodes.csv")
    ep = ep.sort_values("episode_index").reset_index(drop=True)
    n = len(ep)

    # 지시문: 첫 번째가 비어 있으면 두 번째·세 번째를 쓴다
    ins = ep["instruction"].fillna("").astype(str).str.strip()
    for c in ("instruction_2", "instruction_3"):
        if c in ep:
            alt = ep[c].fillna("").astype(str).str.strip()
            ins = ins.where(ins != "", alt)
    uniq, ins_idx = np.unique(ins.to_numpy(), return_inverse=True)
    if uniq[0] != "":                                              # 0번은 항상 빈 지시문
        uniq = np.r_[[""], uniq]
        ins_idx = ins_idx + 1
    parsed = [parse_instruction(s) if s else ("", "") for s in uniq]
    verbs_u = np.array([v for v, _ in parsed], dtype=object)
    objs_u = np.array([o for _, o in parsed], dtype=object)
    verb_ep, obj_ep = verbs_u[ins_idx], objs_u[ins_idx]
    has_ins = ins.to_numpy() != ""

    def vocab(values, special_empty, other, limit=250):
        c = Counter(v for v, h in zip(values, has_ins) if h and v)
        keep = [w for w, k in c.most_common() if k >= a.min_count][:limit]
        labels = [NO_INSTR, special_empty, other] + keep
        index = {w: i for i, w in enumerate(labels)}
        codes = np.array([0 if not h else (1 if not v else index.get(v, 2)) for v, h in zip(values, has_ins)], np.uint8)
        return labels, codes

    verb_labels, verb_codes = vocab(verb_ep, "(동사 미상)", OTHER_VERB)
    obj_labels, obj_codes = vocab(obj_ep, NO_OBJ, OTHER_OBJ)

    site = ep["building"].fillna("(미상)").astype(str) if "building" in ep else pd.Series(["(미상)"] * n)
    smap = site_labels(site, a.show_site_names)
    site_lab = site.map(smap)
    vc = site_lab.value_counts()
    site_labels_list = sorted(vc.index, key=lambda x: (-vc[x], x))
    site_codes = site_lab.map({s: i for i, s in enumerate(site_labels_list)}).to_numpy().astype(np.uint8)

    succ = ep["success"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(2).to_numpy().astype(np.uint8)
    cols = dict(
        verb=verb_codes, obj=obj_codes, site=site_codes, succ=succ,
        grasp=np.clip(ep["n_grasps"].fillna(0).to_numpy(), 0, 255).astype(np.uint8),
        ins=ins_idx.astype(np.uint16),
        dur=q(ep["duration_s"], 10, np.uint16, 65535),
        idle=q(ep["idle_ratio"], 10000, np.uint16, 65535),
        eff=q(ep["path_efficiency"], 10000, np.uint16, 65535),
        jerk=q(ep["jerk_rms"], 100, np.uint16, 65535),
    )
    assert (ep["episode_index"].to_numpy() == np.arange(n)).all(), "episode_index가 0..n-1이 아니에요"

    fr = frame_features(derived / f"frames_{a.task_name}.npz")
    demo = []
    mp = derived / "open_drawer_metrics.csv"
    if mp.exists():
        demo = sorted(int(e) for e in pd.read_csv(mp)["episode_index"])

    out = dict(
        meta=dict(dataset="lerobot/droid_1.0.1", episodes=int(n), frame_episodes=int(len(fr["eid"])),
                  frame_task=a.task_name, instructions=int(len(uniq) - 1), fps=dm.FPS,
                  generated=time.strftime("%Y-%m-%d"), params=dm.DEFAULTS,
                  masked_sites=int(sum(1 for k, v in smap.items() if k != v)), approach_points=24),
        verbs=verb_labels, objects=obj_labels, sites=site_labels_list, instr=[str(s) for s in uniq],
        ep={k: b64(v) for k, v in cols.items()},
        fr={k: b64(v) for k, v in fr.items()},
        demo=demo,
    )
    path = Path(a.out) if a.out else derived / "web_data.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"완료: {path} ({path.stat().st_size / 1e6:.1f} MB), episode {n:,}개, 동사 {len(verb_labels)}개, "
          f"물체 {len(obj_labels)}개, 장소 {len(site_labels_list)}개, 궤적 {len(fr['eid']):,}개, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
