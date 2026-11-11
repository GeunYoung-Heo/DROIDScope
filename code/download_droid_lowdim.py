"""DROID(lerobot/droid_1.0.1)를 영상 없이 받는다. (hf CLI 대신 Python으로 받고 싶을 때)

받는 것: data/ (약 12.1 GB, 저차원 시계열 parquet), meta/ (약 593 MB), README.md
안 받는 것: videos/ (약 400 GB)

실행:
  pip install -U huggingface_hub hf_xet
  hf auth login                     (권장: 익명은 속도 제한에 걸릴 수 있음)
  python download_droid_lowdim.py --dest C:\\droid\\droid_1.0.1
중간에 끊기면 같은 명령을 다시 실행하면 이어서 받는다.
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=r"C:\droid\droid_1.0.1", help="저장 위치 (동기화 폴더 바깥 권장)")
    ap.add_argument("--workers", type=int, default=8, help="동시에 받을 파일 수")
    a = ap.parse_args()

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest).free / 1e9
    print(f"저장 위치: {dest}  (여유 공간 {free_gb:.0f} GB, 필요 약 13 GB)")
    if free_gb < 20:
        print("[주의] 여유 공간이 20 GB보다 적어요. 다른 위치를 고려해 주세요.")

    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="lerobot/droid_1.0.1", repo_type="dataset",
                      allow_patterns=["data/*", "meta/*", "README.md"],
                      local_dir=str(dest), max_workers=a.workers)

    parquet = list((dest / "data").rglob("*.parquet"))
    data_gb = sum(f.stat().st_size for f in parquet) / 1e9
    meta_gb = sum(f.stat().st_size for f in (dest / "meta").rglob("*") if f.is_file()) / 1e9
    print(f"완료: data parquet {len(parquet)}개 ({data_gb:.1f} GB), meta {meta_gb:.2f} GB")
    print("정상 기준: data 약 12.1 GB, meta 약 0.59 GB")


if __name__ == "__main__":
    main()
