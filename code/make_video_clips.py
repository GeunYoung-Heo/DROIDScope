"""데모용 영상 클립: 받아 둔 DROID 영상 파일에서 episode 구간을 잘라, 세 카메라(외부 1 · 외부 2 · 손목)를
가로로 붙인 H.264 mp4로 만든다. 웹 탐색기의 시연 상세 팝업에서 재생한다.

DROID 영상 전체는 수 TB라 발표 데모에 쓸 파일 몇 개만 받는다 (예: 외부 카메라 file-052·053과 같은 episode의 손목 카메라 file-031·032).
  hf download lerobot/droid_1.0.1 --repo-type dataset --local-dir C:\\droid\\droid_1.0.1 \\
     --include "videos/observation.images.exterior_1_left/chunk-000/file-052.mp4" ...

세 카메라 파일이 모두 있는 episode 중에서, 궤적 데이터가 있는(서랍·넣기) 성공 시연을 고른다.
우선순위: 발표 데모 집합(서랍 열기, 정지 비율 높은 순) → 서랍 → 넣기(--max-pickplace개까지).
지금 받아 둔 파일: 외부 카메라 1·2 file-029·031·052·053, 손목 카메라 file-018·031·032
  (정지 비율 상위 '대기형' 서랍 열기 시연 9607·9986이 029·031에 있음)

출력: web/videos/ep_<episode>.mp4, derived/video_clips.json
필요: imageio-ffmpeg (AV1 디코더 libaom과 libx264가 든 ffmpeg),  pip install imageio-ffmpeg
실행: python code\\make_video_clips.py --droid C:\\droid\\droid_1.0.1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMS = ["exterior_1_left", "exterior_2_left", "wrist_left"]


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def load_video_map(droid: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq
    cols = ["episode_index", "length"]
    for c in CAMS:
        k = f"videos/observation.images.{c}/"
        cols += [k + "chunk_index", k + "file_index", k + "from_timestamp", k + "to_timestamp"]
    files = sorted(glob.glob(str(droid / "meta" / "episodes" / "chunk-*" / "*.parquet")))
    return pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files]).set_index("episode_index").sort_index()


def video_path(droid: Path, cam: str, chunk: int, file: int) -> Path:
    return droid / "videos" / f"observation.images.{cam}" / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid", default=os.environ.get("DROID_DIR", r"C:\droid\droid_1.0.1"))
    ap.add_argument("--derived", default=str(HERE.parent / "derived"))
    ap.add_argument("--out", default=str(HERE.parent / "web" / "videos"))
    ap.add_argument("--max", type=int, default=400, help="만들 클립 수 상한")
    ap.add_argument("--max-pickplace", type=int, default=140, help="넣기 시연 클립 수 상한 (서랍·데모 집합은 모두 만듦)")
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    droid, derived, out = Path(a.droid), Path(a.derived), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    vm = load_video_map(droid)
    have = np.ones(len(vm), bool)
    for c in CAMS:
        k = f"videos/observation.images.{c}/"
        ok = [video_path(droid, c, int(ch), int(fi)).exists() for ch, fi in zip(vm[k + "chunk_index"], vm[k + "file_index"])]
        have &= np.array(ok)
    cand = set(vm.index[have].tolist())
    print(f"세 카메라 영상이 모두 있는 episode {len(cand):,}개")

    ep = pd.read_csv(derived / "episodes.csv", usecols=["episode_index", "success"]).set_index("episode_index")
    succ = set(ep.index[ep["success"].astype(str) == "True"].tolist())
    fam = {}
    for name in ("drawer", "pickplace"):
        p = derived / f"frames_{name}.npz"
        if p.exists():
            with np.load(p) as z:
                fam[name] = set(int(e) for e in z["episode_index"])
    demo = set()
    mp = derived / "open_drawer_metrics.csv"
    if mp.exists():
        demo = set(int(e) for e in pd.read_csv(mp)["episode_index"])
    pool = [e for e in sorted(cand) if e in succ]
    made = lambda e: (out / f"ep_{e:06d}.mp4").exists()                       # 이미 만든 클립을 먼저 (다시 돌려도 목록이 바뀌지 않게)
    idle = pd.read_csv(derived / "episodes.csv", usecols=["episode_index", "idle_ratio"]).set_index("episode_index")["idle_ratio"]
    demo_l = sorted([e for e in pool if e in demo], key=lambda e: -float(idle.get(e, 0) or 0))   # 데모 집합: 정지 비율 높은 순
    drawer_l = [e for e in pool if e in fam.get("drawer", set()) and e not in demo]
    pp_l = sorted([e for e in pool if e in fam.get("pickplace", set()) and e not in fam.get("drawer", set())], key=lambda e: (not made(e), e))
    order = demo_l + drawer_l + pp_l[:a.max_pickplace]
    chosen = order[:a.max]
    print(f"클립 대상 {len(chosen)}개 (데모 집합 {sum(e in demo for e in chosen)}, 서랍 {sum(e in fam.get('drawer', set()) for e in chosen)}, "
          f"넣기 {sum(e in fam.get('pickplace', set()) for e in chosen)})")

    ff = ffmpeg_exe()

    def one(e):
        r = vm.loc[e]
        dst = out / f"ep_{e:06d}.mp4"
        dur = float(r["length"]) / 15.0
        if dst.exists() and dst.stat().st_size > 1000:
            return e, dur, "있음"
        cmd = [ff, "-y", "-v", "error"]
        for c in CAMS:
            k = f"videos/observation.images.{c}/"
            src = video_path(droid, c, int(r[k + "chunk_index"]), int(r[k + "file_index"]))
            cmd += ["-c:v", "libaom-av1", "-ss", f"{float(r[k + 'from_timestamp']):.4f}", "-t", f"{dur:.4f}", "-i", str(src)]
        cmd += ["-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3,format=yuv420p", "-r", "15",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-movflags", "+faststart", "-an", str(dst)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        return e, dur, ("만듦" if p.returncode == 0 else "실패: " + p.stderr[-300:])

    clips, fails = {}, []
    with ThreadPoolExecutor(a.workers) as ex:
        for k, (e, dur, msg) in enumerate(ex.map(one, chosen)):
            if msg.startswith("실패"):
                fails.append((e, msg))
            else:
                clips[str(e)] = {"file": f"videos/ep_{e:06d}.mp4", "dur": round(dur, 3)}
            if (k + 1) % 20 == 0 or k + 1 == len(chosen):
                print(f"  {k + 1}/{len(chosen)} ({time.time() - t0:.0f}s)", flush=True)
    for e, m in fails[:5]:
        print("  [실패]", e, m)
    size = sum((out / Path(c["file"]).name).stat().st_size for c in clips.values()) / 1e6
    (derived / "video_clips.json").write_text(json.dumps({"views": ["외부 카메라 1", "외부 카메라 2", "손목 카메라"],
                                                          "clips": clips}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료: 클립 {len(clips)}개 ({size:.1f} MB), 실패 {len(fails)}개, {time.time() - t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
