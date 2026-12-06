"""원본 DROID parquet에서 preprocess.py가 뽑지 않은 값을 추가로 뽑는다.

출력 (기본: Team Project/derived/)
  cameras.csv              공식 episode 95,658개의 외부 카메라 2대 자세 (로봇 base 기준 x, y, z [m], roll, pitch, yaw [rad])
  frames_pickplace.npz     '물체를 집어서 용기에 넣기' episode의 저차원 시계열 (frames_drawer.npz와 같은 형식)
  extras_info.json         사용한 설정과 개수

카메라 자세는 episode 안에서 바뀌지 않아서(확인함) 첫 프레임 값만 쓴다.
좌표 규약: DROID 코드와 같이 R = from_euler("xyz", [roll, pitch, yaw]) (외부 회전), 광축 = R[:, 2] (카메라 +z).

넣기 episode: 첫 지시문(비어 있으면 두 번째)이
  'put/place/drop/insert … in/into/inside …'  또는  'pick/grab/take/lift … put/place/drop/insert … in/into/inside …'
인 episode. episodes.csv의 지시문으로 고른다.

실행:  python code\\extract_extras.py --droid C:\\droid\\droid_1.0.1      (pyarrow 필요, 1~2분)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import preprocess as pp

HERE = Path(__file__).resolve().parent

PICKPLACE_RE = [
    r"^(?:please\s+)?(?:put|place|drop|insert)\b.*\b(?:in|into|inside)\b",
    r"^(?:please\s+)?(?:pick|grab|take|lift)\b.*\b(?:put|place|drop|insert)\b.*\b(?:in|into|inside)\b",
]
CAM_COLS = {
    "ext1": ["camera_extrinsics.exterior_1_left"],
    "ext2": ["camera_extrinsics.exterior_2_left"],
}


def first_instruction(ep: pd.DataFrame) -> pd.Series:
    s = ep["instruction"].fillna("").astype(str).str.strip()
    alt = ep["instruction_2"].fillna("").astype(str).str.strip() if "instruction_2" in ep else s
    return s.where(s != "", alt).str.lower()


def pickplace_ids(ep: pd.DataFrame) -> set[int]:
    first = first_instruction(ep)
    m = np.zeros(len(ep), bool)
    for p in PICKPLACE_RE:
        m |= first.str.contains(p, regex=True).to_numpy()
    return set(int(e) for e in ep["episode_index"].to_numpy()[m])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid", default=os.environ.get("DROID_DIR", r"C:\droid\droid_1.0.1"))
    ap.add_argument("--derived", default=str(HERE.parent / "derived"))
    ap.add_argument("--max-files", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    droid, derived = Path(a.droid), Path(a.derived)

    ep = pd.read_csv(derived / "episodes.csv", usecols=["episode_index", "instruction", "instruction_2"])
    want = pickplace_ids(ep)
    print(f"넣기 episode (지시문 기준) {len(want):,}개")

    files = pp.list_files(droid)
    files = files[:a.max_files] if a.max_files else files
    cols = pp.resolve_columns(files[0])
    cols = {k: cols[k] for k in ("episode_index", "frame_index", "timestamp", "cart", "grip", "index")}
    import pyarrow.parquet as pq
    names = set(pq.read_schema(files[0]).names)
    for k, cands in CAM_COLS.items():
        hit = next((c for c in cands if c in names), None)
        if hit is None:
            raise SystemExit(f"[오류] 카메라 열이 없어요: {cands}")
        cols[k] = hit
    meta = pp.load_episode_meta(droid)

    cams = {}
    target = {"episode_index": [], "xyz": [], "rpy": [], "grip": [], "t": []}
    for i, f in enumerate(files):
        chunk_i, file_i = pp.file_ids(f)
        d = pp.read_file(f, cols)
        if "index" in d and np.any(np.diff(d["index"]) < 0):
            o = np.argsort(d["index"], kind="stable")
            d = {k: v[o] for k, v in d.items()}
        epi = d["episode_index"].astype(np.int64)
        for eid, s, e in pp.episode_blocks(epi, d["frame_index"].astype(np.int64)):
            info = meta.get(eid) if meta is not None else None
            if meta is not None:
                if info is None or (chunk_i, file_i) != info[:2]:
                    continue
                if int(d["index"][s]) != info[2] or int(d["index"][e - 1]) + 1 != info[3]:
                    continue
            if eid in cams:
                continue
            cams[eid] = np.r_[d["ext1"][s], d["ext2"][s]].astype(np.float64)
            if eid in want:
                order = np.argsort(d["frame_index"][s:e], kind="stable") + s
                target["episode_index"].append(eid)
                target["xyz"].append(d["cart"][order, :3].astype(np.float32))
                target["rpy"].append(d["cart"][order, 3:6].astype(np.float32))
                target["grip"].append(d["grip"][order].astype(np.float32))
                target["t"].append(d["timestamp"][order].astype(np.float32))
        print(f"  [{i + 1}/{len(files)}] {Path(f).name}: 카메라 {len(cams):,}개, 넣기 {len(target['episode_index']):,}개, "
              f"{time.time() - t0:.0f}s", flush=True)

    keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    eids = sorted(cams)
    arr = np.stack([cams[e] for e in eids])
    cam_df = pd.DataFrame(arr, columns=[f"c1_{k}" for k in keys] + [f"c2_{k}" for k in keys])
    cam_df.insert(0, "episode_index", eids)
    cam_df.to_csv(derived / "cameras.csv", index=False, float_format="%.6f")

    n = len(target["episode_index"])
    if n:
        o = np.argsort(target["episode_index"])
        lens = np.array([len(target["xyz"][k]) for k in o])
        np.savez_compressed(
            derived / "frames_pickplace.npz",
            episode_index=np.array(target["episode_index"], dtype=np.int64)[o],
            offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            **{k: np.concatenate([target[k][j] for j in o]) for k in ("xyz", "rpy", "grip", "t")},
        )
    uniq = len(np.unique(np.round(arr, 4), axis=0))
    info = dict(files=len(files), camera_episodes=len(eids), unique_camera_pairs=int(uniq),
                pickplace_episodes=n, pickplace_regex=PICKPLACE_RE, columns=cols,
                seconds=round(time.time() - t0, 1))
    (derived / "extras_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료: 카메라 {len(eids):,}개 (서로 다른 카메라 쌍 {uniq:,}개), 넣기 프레임 {n:,}개, {info['seconds']}s")


if __name__ == "__main__":
    main()
