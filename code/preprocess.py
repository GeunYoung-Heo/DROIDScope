"""DROID(lerobot/droid_1.0.1, 영상 제외)를 읽어 분석용 파일을 만든다.

출력 (기본: Team Project/derived/)
  episodes.csv              공식 episode(meta/episodes 기준 95,658개)의 metadata + 품질 지표
  frames_<task>.npz          대상 task episode의 저차원 시계열 (end-effector 위치·자세, gripper, 시간)
  orphan_blocks.csv          data 파일에는 있지만 meta/episodes가 가리키지 않는 구간 목록 (진단용)
  preprocess_info.json       사용한 설정과 개수 요약

참고: droid_1.0.1의 data 파일에는 meta가 가리키지 않는 episode 구간이 섞여 있고,
      그중 상당수가 공식 episode와 같은 episode_index를 쓴다 (2026-11 확인).
      그래서 meta/episodes의 (파일 번호, index 범위)와 일치하는 구간만 공식 episode로 쓴다.

실행 예 (Windows PowerShell):
  pip install -r requirements.txt
  python preprocess.py --droid C:\\droid\\droid_1.0.1
  python preprocess.py --droid C:\\droid\\droid_1.0.1 --task-regex "\\bcup\\b" --task-name cup
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import droid_metrics as dm

HERE = Path(__file__).resolve().parent

REQUIRED = {
    "episode_index": ["episode_index"],
    "frame_index": ["frame_index"],
    "timestamp": ["timestamp"],
    "cart": ["observation.state.cartesian_position", "observation.cartesian_position"],
    "grip": ["observation.state.gripper_position", "observation.gripper_position"],
}
INDEX_COL = ["index"]          # 전체 데이터셋 기준 frame 번호 (meta와 맞춰 보는 데 사용)
OPTIONAL = {
    "instruction": ["language_instruction"],
    "instruction_2": ["language_instruction_2"],
    "instruction_3": ["language_instruction_3"],
    "success": ["is_episode_successful"],
    "building": ["building"],
    "collector_id": ["collector_id"],
    "date": ["date"],
    "task_category": ["task_category"],
}


# ---------------------------------------------------------------- parquet I/O (pyarrow)
def list_files(droid_dir: Path):
    files = sorted(glob.glob(str(droid_dir / "data" / "chunk-*" / "*.parquet")))
    if not files:
        sys.exit(f"[오류] parquet 파일을 찾지 못했어요: {droid_dir / 'data'}\n"
                 "--droid 경로가 data/, meta/ 폴더가 있는 위치인지 확인해 주세요.")
    return files


def resolve_columns(first_file: str):
    import pyarrow.parquet as pq
    names = set(pq.read_schema(first_file).names)
    cols, missing = {}, []
    for key, cands in REQUIRED.items():
        hit = next((c for c in cands if c in names), None)
        if hit is None:
            missing.append(f"{key} (후보: {cands})")
        cols[key] = hit
    if missing:
        sys.exit("[오류] 필요한 열이 없어요: " + ", ".join(missing) +
                 "\n파일에 있는 열: " + ", ".join(sorted(names)))
    for key, cands in OPTIONAL.items():
        cols[key] = next((c for c in cands if c in names), None)
    cols["index"] = next((c for c in INDEX_COL if c in names), None)
    return cols


def load_episode_meta(droid_dir: Path):
    """meta/episodes/*.parquet → {episode_index: (chunk, file, from_index, to_index)}."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(droid_dir / "meta" / "episodes" / "chunk-*" / "*.parquet")))
    if not files:
        print("[주의] meta/episodes를 찾지 못해 중복 제거 없이 진행해요.")
        return None
    names = pq.read_schema(files[0]).names
    want = ["episode_index", "data/chunk_index", "data/file_index", "dataset_from_index", "dataset_to_index"]
    miss = [w for w in want if w not in names]
    if miss:
        print("[주의] meta/episodes에 필요한 열이 없어 중복 제거 없이 진행해요:", miss)
        print("       meta/episodes 열:", [n for n in names if not n.startswith("stats/")][:40])
        return None
    lut = {}
    for f in files:
        t = pq.ParquetFile(f).read(columns=want).to_pydict()
        for e, c, fi, a, b in zip(*(t[w] for w in want)):
            lut[int(e)] = (int(c), int(fi), int(a), int(b))
    return lut


def file_ids(path: str):
    """'.../chunk-000/file-123.parquet' → (0, 123)."""
    m = re.search(r"chunk-(\d+)[\\/]+file-(\d+)\.parquet$", path.replace("\\", "/"))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def _to_numpy(col):
    """pyarrow 열 → numpy. list 타입이면 (n, d) 배열, 길이 1 list면 (n,)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    t = arr.type
    if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        n = len(arr)
        if pa.types.is_string(t.value_type) or pa.types.is_large_string(t.value_type):
            return np.asarray(pc.list_element(arr, 0).to_pylist(), dtype=object)
        flat = arr.flatten().to_numpy(zero_copy_only=False)
        out = flat.reshape(n, -1) if n else flat.reshape(0, 0)
        return out[:, 0] if out.ndim == 2 and out.shape[1] == 1 else out
    if pa.types.is_dictionary(t):
        arr = arr.cast(t.value_type)
        t = arr.type
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return np.asarray(arr.to_pylist(), dtype=object)
    return arr.to_numpy(zero_copy_only=False)


def read_file(path: str, cols: dict) -> dict:
    """필요한 열만 읽는다. 열 이름에 점(.)이 있어 선택이 실패하면 전체를 읽고 고른다."""
    import pyarrow.parquet as pq
    use = {k: v for k, v in cols.items() if v is not None}
    names = list(dict.fromkeys(use.values()))
    try:
        tbl = pq.ParquetFile(path).read(columns=names)
        missing = [n for n in names if n not in tbl.column_names]
        if missing:
            raise KeyError(missing)
    except Exception:
        tbl = pq.read_table(path)
    return {k: _to_numpy(tbl.column(v)) for k, v in use.items()}


# ---------------------------------------------------------------- main loop
def episode_blocks(ep: np.ndarray, frame: np.ndarray):
    """episode 구간 (episode_index, start, end). episode_index가 바뀌거나 frame_index가 다시 시작되면 끊는다.

    같은 episode_index를 쓰는 서로 다른 구간이 붙어 있어도 frame_index가 0으로 돌아가므로 분리된다.
    """
    if len(ep) == 0:
        return []
    cut = np.where((np.diff(ep) != 0) | (np.diff(frame) <= 0))[0] + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(ep)]])
    return [(int(ep[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def as_text(x):
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", "ignore")
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


def run(files, cols, task_re, out_dir: Path, task_name: str, params: dict, reader=read_file,
        max_files=None, meta=None):
    rows, orphans = [], []
    target = {"episode_index": [], "xyz": [], "rpy": [], "grip": [], "t": []}
    seen = set()
    t0 = time.time()
    files = files[:max_files] if max_files else files
    text_keys = ("instruction", "instruction_2", "instruction_3")

    def finish(ep_id, d, chunk_i, file_i):
        order = np.argsort(d["frame_index"], kind="stable")
        xyz = d["cart"][order, :3].astype(np.float64)
        rpy = d["cart"][order, 3:6].astype(np.float64)
        grip = d["grip"][order].astype(np.float64)
        t = d["timestamp"][order].astype(np.float64)
        meta_txt = {k: as_text(d[k][0]) for k in text_keys + ("building", "collector_id", "date", "task_category") if k in d}
        if "success" in d:
            s0 = d["success"][0]
            meta_txt["success"] = bool(s0) if s0 is not None else None
        m = dm.episode_metrics(xyz, rpy, grip, t, params)
        text = " | ".join(meta_txt.get(k, "") for k in text_keys)
        is_target = bool(task_re.search(text.lower()))
        rows.append(dict(episode_index=ep_id, chunk_index=chunk_i, file_index=file_i, **meta_txt, **m, target=is_target))
        if is_target:
            target["episode_index"].append(ep_id)
            target["xyz"].append(xyz.astype(np.float32))
            target["rpy"].append(rpy.astype(np.float32))
            target["grip"].append(grip.astype(np.float32))
            target["t"].append(t.astype(np.float32))

    for i, f in enumerate(files):
        chunk_i, file_i = file_ids(f)
        d = reader(f, cols)
        if "index" in d and np.any(np.diff(d["index"]) < 0):          # 행 순서가 섞여 있으면 index 순으로
            o = np.argsort(d["index"], kind="stable")
            d = {k: v[o] for k, v in d.items()}
        ep = d["episode_index"].astype(np.int64)
        for eid, s, e in episode_blocks(ep, d["frame_index"].astype(np.int64)):
            part = {k: v[s:e] for k, v in d.items()}
            reason = None
            if meta is not None:
                info_e = meta.get(eid)
                if info_e is None:
                    reason = "not_in_meta"
                elif (chunk_i, file_i) != info_e[:2]:
                    reason = "other_file"
                elif "index" in part and (int(part["index"][0]) != info_e[2] or int(part["index"][-1]) + 1 != info_e[3]):
                    reason = "index_mismatch"
            if reason is None and eid in seen:
                reason = "duplicate"
            if reason is not None:
                orphans.append(dict(episode_index=eid, chunk_index=chunk_i, file_index=file_i, reason=reason,
                                    index_start=int(part["index"][0]) if "index" in part else -1,
                                    length=e - s, instruction=as_text(part["instruction"][0]) if "instruction" in part else "",
                                    building=as_text(part["building"][0]) if "building" in part else ""))
                continue
            seen.add(eid)
            finish(eid, part, chunk_i, file_i)
        print(f"  [{i + 1}/{len(files)}] {Path(f).name}: 공식 episode {len(rows):,}개, 제외한 구간 {len(orphans):,}개, "
              f"대상 {len(target['episode_index']):,}개, {time.time() - t0:.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("episode_index")
    df.to_csv(out_dir / "episodes.csv", index=False, encoding="utf-8-sig")
    orph = pd.DataFrame(orphans)
    orph.to_csv(out_dir / "orphan_blocks.csv", index=False, encoding="utf-8-sig")

    n = len(target["episode_index"])
    if n:
        lens = np.array([len(x) for x in target["xyz"]])
        np.savez_compressed(
            out_dir / f"frames_{task_name}.npz",
            episode_index=np.array(target["episode_index"], dtype=np.int64),
            offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            xyz=np.concatenate(target["xyz"]), rpy=np.concatenate(target["rpy"]),
            grip=np.concatenate(target["grip"]), t=np.concatenate(target["t"]),
        )
    qs = [0, 5, 25, 50, 75, 95, 100]
    if n:
        allg = np.concatenate(target["grip"])
        allv = np.concatenate([dm.speeds(x.astype(float), None, g.astype(float), tt.astype(float))[0]
                               for x, g, tt in zip(target["xyz"], target["grip"], target["t"])])
        grip_q = {f"p{q}": round(float(np.percentile(allg, q)), 3) for q in qs}
        speed_q = {f"p{q}": round(float(np.percentile(allv, q)), 4) for q in qs}
    else:
        grip_q = speed_q = {}
    info = dict(files=len(files), episodes=int(len(df)), meta_episodes=(len(meta) if meta is not None else None),
                orphan_blocks=int(len(orph)), orphan_frames=int(orph["length"].sum()) if len(orph) else 0,
                orphan_reasons=orph["reason"].value_counts().to_dict() if len(orph) else {},
                target_episodes=int(n), task_name=task_name, task_regex=task_re.pattern,
                grip_quantiles=grip_q, speed_quantiles=speed_q, params=params, columns=cols,
                seconds=round(time.time() - t0, 1))
    (out_dir / "preprocess_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return df, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid", default=os.environ.get("DROID_DIR", r"C:\droid\droid_1.0.1"),
                    help="data/ 와 meta/ 가 들어 있는 폴더")
    ap.add_argument("--out", default=str(HERE.parent / "derived"), help="결과 저장 폴더")
    ap.add_argument("--task-regex", default=r"\bdrawers?\b",
                    help="frames 파일에 담을 task를 고르는 정규식 (세 지시문 중 하나라도, 소문자 기준)")
    ap.add_argument("--task-name", default="drawer")
    ap.add_argument("--max-files", type=int, default=None, help="테스트용: 앞의 N개 파일만 처리")
    ap.add_argument("--no-meta-filter", action="store_true", help="meta/episodes 기준 중복 제거를 끔")
    for k, v in dm.DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    a = ap.parse_args()

    params = {k: getattr(a, k) for k in dm.DEFAULTS}
    droid = Path(a.droid)
    files = list_files(droid)
    size_gb = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"DROID parquet {len(files)}개 ({size_gb:.1f} GB) 발견: {droid}")
    cols = resolve_columns(files[0])
    print("사용할 열:", json.dumps({k: v for k, v in cols.items() if v}, ensure_ascii=False))
    meta = None if a.no_meta_filter else load_episode_meta(droid)
    if meta is not None:
        print(f"meta/episodes: 공식 episode {len(meta):,}개")
        if cols.get("index") is None:
            print("[주의] data에 index 열이 없어 파일 번호로만 맞춰 봐요.")
    df, info = run(files, cols, re.compile(a.task_regex), Path(a.out), a.task_name, params,
                   max_files=a.max_files, meta=meta)
    print(f"\n완료: 공식 episode {info['episodes']:,}개 (meta 기준 {info['meta_episodes']}), "
          f"제외한 구간 {info['orphan_blocks']:,}개 ({info['orphan_frames']:,} frame, {info['orphan_reasons']})")
    print(f"대상 task '{a.task_name}' {info['target_episodes']:,}개, {info['seconds']}s\n저장 위치: {Path(a.out).resolve()}")
    if info.get("target_episodes"):
        print("\n[임계값 점검용] 대상 episode의 gripper 값 분위수:", info["grip_quantiles"])
        print("[임계값 점검용] 대상 episode의 선속도(m/s) 분위수:", info["speed_quantiles"])


if __name__ == "__main__":
    main()
