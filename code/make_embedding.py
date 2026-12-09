"""웹 탐색기의 '시연 지도'(STEP 4 ①)에 쓸 2차원 투영과 투영 신뢰도를 만든다.

입력: derived/web_data.json (make_web_data.py가 만든 것)
출력: derived/embedding.json  → web/build_web.py가 있으면 함께 넣는다

  - 고차원 특징: 궤적 종류(서랍·넣기)마다, 잡는 지점에 맞춘 접근 경로 24점 + 잡은 뒤 경로 12점의 (x, y, z)
    = 108차원 (단위 m). 웹에 들어간 값(mm 정수)을 그대로 써서 브라우저의 '비슷한 시연' 계산과 같은 공간이다.
    좌표가 모두 같은 단위라 차원별 표준화는 하지 않는다 (하면 거의 안 움직이는 축이 과장된다).
  - 투영 두 가지 (강의 L8: local 과제는 t-SNE·UMAP, global 과제는 PCA·MDS):
      t-SNE  가까운 이웃 구조(군집·이상 시연)를 보는 지도. 군집 사이 거리·크기·밀도는 뜻이 없다.
      PCA    전체 거리와 퍼짐을 보는 지도. 대신 가까운 이웃은 많이 겹친다.
    t-SNE는 PCA 지도에 회전·뒤집기만 맞춰(Procrustes) 두 지도 사이를 오갈 때 방향이 유지되게 한다.
  - 투영 신뢰도 (Venna & Kaski 2001, ZADU와 같은 정의):
      Trustworthiness T(k)  지도에서 가까운 k개가 원래 공간에서도 가까운가 (False neighbor가 적을수록 1)
      Continuity      C(k)  원래 공간에서 가까운 k개가 지도에서도 가까운가 (Missing neighbor가 적을수록 1)
      이웃 보존 수          점마다 두 공간의 k-NN이 겹치는 개수 (0..k) → 지도에서 점별 왜곡 표시
      거리 순위 상관 ρ      표본 점 쌍의 원래 거리와 지도 거리의 Spearman 상관 (global 구조)

실행: python make_embedding.py               필요 패키지: numpy, scipy, scikit-learn
"""
from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent


def dec(s: str, dtype) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


# ---------------------------------------------------------------- 특징
def family_features(D: dict) -> list[dict]:
    """web_data.json → 궤적 종류별 (frame 번호 j, 108차원 특징 X [m])."""
    fr, meta = D["fr"], D["meta"]
    nap, naf = meta["approach_points"], meta["after_points"]
    fam = dec(fr["fam"], np.uint8)
    mode = dec(fr["mode"], np.uint8)
    app = dec(fr["app"], np.int16).reshape(-1, nap * 3).astype(np.float64) / 1000
    aft = dec(fr["aft"], np.int16).reshape(-1, naf * 3).astype(np.float64) / 1000
    out = []
    for f, info in enumerate(D["fams"]):
        js = np.flatnonzero((fam == f) & (mode > 0))          # 정렬된(잡기·접촉 지점이 있는) 시연만
        X = np.hstack([app[js], aft[js]])
        out.append(dict(fam=f, key=info["key"], label=info["label"], j=js.astype(np.int32), X=X))
    return out


# ---------------------------------------------------------------- 이웃과 순위
def knn(A: np.ndarray, k: int) -> np.ndarray:
    """자기 자신을 뺀 k-NN 번호 (n, k)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(A)
    idx = nn.kneighbors(A, return_distance=False)
    out = np.empty((len(A), k), np.int64)
    for i, row in enumerate(idx):
        row = row[row != i][:k]                               # 같은 좌표가 있으면 자기가 맨 앞이 아닐 수 있음
        out[i] = row
    return out


def ranks(A: np.ndarray, Q: np.ndarray, chunk: int = 384) -> np.ndarray:
    """i에서 본 거리 순위: Q[i]에 든 점 각각이 i의 몇 번째 이웃인지 (1부터, 자기 자신 제외). Q의 -1은 건너뜀."""
    n = len(A)
    out = np.zeros(Q.shape, np.int64)
    sq = (A ** 2).sum(1)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        Dm = sq[s:e, None] + sq[None, :] - 2 * A[s:e] @ A.T
        np.maximum(Dm, 0, out=Dm)
        Dm[np.arange(e - s), np.arange(s, e)] = -1.0          # 자기 자신은 항상 맨 앞
        q = Q[s:e]
        dq = np.take_along_axis(Dm, np.where(q < 0, 0, q), axis=1)
        Ds = np.sort(Dm, axis=1)
        for r in range(e - s):
            out[s + r] = np.searchsorted(Ds[r], dq[r], side="left")   # 더 가까운 점 수 (자기 포함) = 1부터 센 순위
    return np.maximum(out, 1)


def reliability(X: np.ndarray, Y: np.ndarray, NH: np.ndarray, k: int) -> dict:
    """점별·전체 Trustworthiness, Continuity, 이웃 보존 수."""
    n = len(X)
    NL = knn(Y, k)
    U = np.full((n, k), -1, np.int64)                          # 지도 이웃인데 원래 이웃이 아님 (False neighbor)
    V = np.full((n, k), -1, np.int64)                          # 원래 이웃인데 지도 이웃이 아님 (Missing neighbor)
    ov = np.zeros(n, np.int64)
    for i in range(n):
        h, l = set(NH[i].tolist()), set(NL[i].tolist())
        u = [j for j in NL[i] if j not in h]
        v = [j for j in NH[i] if j not in l]
        U[i, :len(u)] = u
        V[i, :len(v)] = v
        ov[i] = k - len(u)
    rH = ranks(X, U)
    rL = ranks(Y, V)
    norm = 2.0 / (k * (2 * n - 3 * k - 1))
    t = 1 - norm * np.where(U >= 0, np.maximum(rH - k, 0), 0).sum(1)
    c = 1 - norm * np.where(V >= 0, np.maximum(rL - k, 0), 0).sum(1)
    return dict(t=t, c=c, ov=ov, NL=NL)


def rank_corr(X: np.ndarray, Y: np.ndarray, m: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(m, len(X)), replace=False)
    return float(spearmanr(pdist(X[idx]), pdist(Y[idx])).statistic)


def normalize(Y: np.ndarray) -> np.ndarray:
    Y = Y - np.median(Y, axis=0)
    return Y / np.abs(Y).max()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default=str(HERE.parent / "derived"))
    ap.add_argument("--k", type=int, default=10, help="신뢰도와 '비슷한 시연'에 쓰는 이웃 수")
    ap.add_argument("--perplexity", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rho-sample", type=int, default=2000, help="거리 순위 상관을 계산할 표본 점 수")
    a = ap.parse_args()

    derived = Path(a.derived)
    D = json.loads((derived / "web_data.json").read_text(encoding="utf-8"))
    out = dict(method="t-SNE", params=dict(perplexity=a.perplexity, init="pca", learning_rate="auto", max_iter=1000,
                                           seed=a.seed, library=f"scikit-learn {sklearn.__version__}"),
               k=a.k, dims=0, features="잡는 지점 기준 접근 경로 24점 + 잡은 뒤 경로 12점의 (x, y, z), 단위 m, 표준화 안 함",
               fams=[])
    for F in family_features(D):
        t0 = time.time()
        X, n = F["X"], len(F["X"])
        out["dims"] = int(X.shape[1])
        print(f"[{F['label']}] {n:,}개 · {X.shape[1]}차원")
        NH = knn(X, a.k)
        pca = PCA(n_components=2, random_state=a.seed).fit(X)
        P = normalize(pca.transform(X))
        T = TSNE(n_components=2, perplexity=a.perplexity, init="pca", learning_rate="auto", max_iter=1000,
                 random_state=a.seed).fit_transform(X)
        T = normalize(T)
        R, _ = orthogonal_procrustes(T, P)                    # 회전·뒤집기만 (모양은 그대로)
        T = normalize(T @ R)
        print(f"  투영 {time.time() - t0:.0f}s")
        fam_out = dict(fam=F["fam"], key=F["key"], label=F["label"], n=n, j=b64(F["j"]), score={})
        for name, Y in (("tsne", T), ("pca", P)):
            rel = reliability(X, Y, NH, a.k)
            rho = rank_corr(X, Y, a.rho_sample, a.seed)
            sc = dict(T=round(float(rel["t"].mean()), 4), C=round(float(rel["c"].mean()), 4),
                      ov=round(float(rel["ov"].mean() / a.k), 4), rho=round(rho, 4))
            if name == "pca":
                sc["evr"] = [round(float(v), 4) for v in pca.explained_variance_ratio_]
            fam_out["score"][name] = sc
            fam_out[name] = b64(np.round(Y * 32000).astype(np.int16).reshape(-1))
            fam_out["ov_" + name] = b64(rel["ov"].astype(np.uint8))
            # 점별 왜곡 정도 (CheckViz처럼 두 가지로): 1 − t_i = False neighbor 쪽, 1 − c_i = Missing neighbor 쪽
            # 0.001 단위 정수, 0.255에서 자름 (그 이상은 같은 색)
            fam_out["fs_" + name] = b64(np.clip(np.round((1 - rel["t"]) * 1000), 0, 255).astype(np.uint8))
            fam_out["ms_" + name] = b64(np.clip(np.round((1 - rel["c"]) * 1000), 0, 255).astype(np.uint8))
            print(f"  {name}: T={sc['T']:.3f} C={sc['C']:.3f} 이웃 보존 {sc['ov'] * 100:.0f}% ρ={sc['rho']:.3f}")
        fam_out["secs"] = round(time.time() - t0, 1)
        out["fams"].append(fam_out)
    p = derived / "embedding.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"완료: {p} ({p.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
