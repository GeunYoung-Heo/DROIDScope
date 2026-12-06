"""DROIDScope 공용 함수: episode 단위 지표, 상태 분할, 궤적 정렬, 군집화.

numpy만 사용한다 (scipy·scikit-learn 없이 동작).
좌표 단위: end-effector 위치는 m, 자세(roll, pitch, yaw)는 rad, gripper 위치는 0(열림)~1(닫힘).
"""
from __future__ import annotations

import numpy as np

FPS = 15.0

# 기본 임계값 (실제 데이터를 보고 조정할 것)
DEFAULTS = dict(
    v_idle=0.01,        # m/s, 이보다 느리면 '정지' 후보
    w_idle=0.10,        # rad/s, 손목 회전도 거의 없어야 정지
    g_rate_idle=0.10,   # 1/s, gripper도 거의 안 움직여야 정지
    min_idle_s=0.5,     # s, 이 시간 이상 이어져야 정지 구간
    close_on=0.30,      # gripper가 이 값 위로 올라가면 '닫힘' 시작
    close_off=0.20,     # 이 값 아래로 내려가면 '열림' (hysteresis)
)

MOVE, IDLE, CLOSED, STANDBY = 0, 1, 2, 3     # STANDBY: 움직이기 전·움직임이 끝난 뒤의 정지 (대기)


# ---------------------------------------------------------------- basics
def moving_average(x: np.ndarray, w: int = 3) -> np.ndarray:
    """길이를 유지하는 이동평균 (가장자리는 edge padding)."""
    if w <= 1 or len(x) < w:
        return x.astype(float)
    pad = w // 2
    if x.ndim == 1:
        xp = np.pad(x.astype(float), (pad, w - 1 - pad), mode="edge")
        return np.convolve(xp, np.ones(w) / w, mode="valid")
    xp = np.pad(x.astype(float), ((pad, w - 1 - pad), (0, 0)), mode="edge")
    k = np.ones(w) / w
    return np.stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


def time_steps(t: np.ndarray | None, n: int) -> np.ndarray:
    """프레임 간 시간 간격(길이 n-1). timestamp가 이상하면 1/FPS로 대체."""
    if t is None or len(t) != n:
        return np.full(max(n - 1, 0), 1.0 / FPS)
    dt = np.diff(t.astype(float))
    bad = ~np.isfinite(dt) | (dt <= 0) | (dt > 1.0)
    dt[bad] = 1.0 / FPS
    return dt


def runs(mask: np.ndarray):
    """True가 연속된 구간의 (시작, 끝) 목록. 끝은 포함하지 않음."""
    if len(mask) == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ---------------------------------------------------------------- per-frame states
def speeds(xyz: np.ndarray, rpy: np.ndarray | None, grip: np.ndarray, t: np.ndarray | None):
    """프레임별 선속도(m/s), 회전 속도(rad/s), gripper 변화율(1/s). 길이 n."""
    n = len(xyz)
    dt = time_steps(t, n)
    if n < 2:
        z = np.zeros(n)
        return z, z, z
    xs = moving_average(xyz, 5)                    # 0.33 s 창으로 센서·조종 떨림을 줄임
    v = np.linalg.norm(np.diff(xs, axis=0), axis=1) / dt
    if rpy is not None:
        d = np.diff(rpy.astype(float), axis=0)
        d = (d + np.pi) % (2 * np.pi) - np.pi          # 각도 wrap 처리
        w = np.linalg.norm(d, axis=1) / dt
    else:
        w = np.zeros(n - 1)
    g = np.abs(np.diff(grip.astype(float))) / dt
    pad = lambda a: np.concatenate([a[:1], a])      # noqa: E731  길이를 n으로 맞춤
    return pad(v), moving_average(pad(w), 3), moving_average(pad(g), 3)


def gripper_closed(grip: np.ndarray, close_on: float, close_off: float) -> np.ndarray:
    """hysteresis로 gripper '닫힘' 상태를 판정 (노이즈로 깜빡이지 않게)."""
    closed = np.zeros(len(grip), dtype=bool)
    state = False
    for i, g in enumerate(grip):
        if not state and g >= close_on:
            state = True
        elif state and g <= close_off:
            state = False
        closed[i] = state
    return closed


def frame_states(xyz, rpy, grip, t, p=DEFAULTS):
    """프레임별 상태 (MOVE=0, IDLE=1, CLOSED=2)와 보조 신호."""
    v, w, g = speeds(xyz, rpy, grip, t)
    closed = gripper_closed(grip, p["close_on"], p["close_off"])
    still = (v < p["v_idle"]) & (w < p["w_idle"]) & (g < p["g_rate_idle"])
    idle = np.zeros(len(xyz), dtype=bool)
    min_len = int(round(p["min_idle_s"] * FPS))
    for a, b in runs(still):
        if b - a >= min_len:
            idle[a:b] = True
    states = np.full(len(xyz), MOVE, dtype=np.uint8)
    states[idle] = IDLE
    states[closed] = CLOSED                       # 잡고 있는 동안은 '닫힘'으로 표시
    return states, v, closed, idle


def active_span(xyz: np.ndarray, tol: float = 0.02):
    """실제로 움직이는 구간 [a, b).

    a = 시작 위치에서 tol(m) 이상 벗어난 첫 프레임, b = 마지막 위치에서 tol 이상 떨어져 있던 마지막 프레임 + 1.
    이 구간 밖의 정지는 '대기'(녹화 시작 직후·종료 직전), 안의 정지는 '작업 중 정지'로 본다.
    """
    n = len(xyz)
    if n < 2:
        return 0, n
    xs = moving_average(xyz, 5)
    o0 = np.where(np.linalg.norm(xs - xs[0], axis=1) > tol)[0]
    o1 = np.where(np.linalg.norm(xs - xs[-1], axis=1) > tol)[0]
    if len(o0) == 0 or len(o1) == 0 or o0[0] >= o1[-1] + 1:
        return 0, n
    return int(o0[0]), int(o1[-1]) + 1


def split_idle(idle: np.ndarray, xyz: np.ndarray, tol: float = 0.02):
    """정지 프레임을 (대기, 작업 중 정지)로 나눈다. 반환: standby, hesitation, (a, b)."""
    a, b = active_span(xyz, tol)
    standby = idle.copy()
    standby[a:b] = False
    hes = idle.copy()
    hes[:a] = False
    hes[b:] = False
    return standby, hes, (a, b)


# ---------------------------------------------------------------- episode metrics
def episode_metrics(xyz, rpy, grip, t, p=DEFAULTS) -> dict:
    """episode 하나의 품질 지표."""
    n = len(xyz)
    out = dict(length=n, duration_s=float(n / FPS))
    if t is not None and n > 1 and np.isfinite(t).all():
        out["duration_s"] = float(max(t[-1] - t[0], 0) + 1.0 / FPS)
    if n < 5:
        out.update(idle_ratio=np.nan, standby_s=np.nan, hesitation_s=np.nan, hesitation_ratio=np.nan,
                   n_grasps=0, path_length_m=np.nan, path_efficiency=np.nan,
                   jerk_rms=np.nan, workspace_m3=np.nan, mean_speed=np.nan, first_grasp_s=np.nan)
        return out
    states, v, closed, idle = frame_states(xyz, rpy, grip, t, p)
    standby, hes, (a, b) = split_idle(idle, xyz)
    onsets = np.where(np.diff(closed.astype(int)) == 1)[0] + 1
    if closed[0]:
        onsets = np.concatenate([[0], onsets])
    releases = np.where(np.diff(closed.astype(int)) == -1)[0] + 1

    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    path = float(steps.sum())
    keys = sorted(set([0, n - 1] + list(onsets) + list(releases)))
    straight = float(sum(np.linalg.norm(xyz[b] - xyz[a]) for a, b in zip(keys[:-1], keys[1:])))
    eff = straight / path if path > 1e-6 else np.nan

    dt = 1.0 / FPS
    xs = moving_average(xyz, 5)
    jerk = np.diff(xs, n=3, axis=0) / dt ** 3 if n > 8 else np.zeros((1, 3))
    span = xyz.max(axis=0) - xyz.min(axis=0)

    out.update(
        idle_ratio=float(idle.mean()),
        standby_s=float(standby.sum() / FPS),               # 움직이기 전·끝난 뒤 정지 (s)
        hesitation_s=float(hes.sum() / FPS),                # 작업 중 정지 (s)
        hesitation_ratio=float(hes.sum() / max(b - a, 1)),  # 작업 중 정지 / 움직이는 구간 길이
        n_grasps=int(len(onsets)),
        path_length_m=path,
        path_efficiency=float(min(eff, 1.0)) if np.isfinite(eff) else np.nan,
        jerk_rms=float(np.sqrt(np.mean(np.sum(jerk ** 2, axis=1)))),
        workspace_m3=float(np.prod(np.maximum(span, 1e-3))),
        mean_speed=float(np.mean(v)),
        first_grasp_s=float(onsets[0] / FPS) if len(onsets) else np.nan,
    )
    return out


# ---------------------------------------------------------------- trajectory alignment
def resample_by_arclength(points: np.ndarray, k: int) -> np.ndarray:
    """경로를 호 길이 기준으로 k개 점으로 다시 샘플링 (멈춘 구간에 점이 몰리지 않게)."""
    if len(points) == 1:
        return np.repeat(points, k, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return np.repeat(points[:1], k, axis=0)
    q = np.linspace(0, s[-1], k)
    return np.stack([np.interp(q, s, points[:, j]) for j in range(points.shape[1])], axis=1)


def contact_index(xyz: np.ndarray, min_reach: float = 0.05):
    """잡기가 없을 때의 '접촉' 시점: 시작 위치에서 수평으로 가장 멀리 나간 프레임 (min_reach m 미만이면 None)."""
    d = np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1)
    c = int(np.argmax(d))
    return c if d[c] >= min_reach else None


def approach_angle(xyz: np.ndarray, g: int | None, dist: float = 0.10) -> float:
    """잡기(또는 접촉) 직전 dist m 동안의 진행 방향이 수평면과 이루는 각(도).

    +: 위에서 내려오며 접근, -: 아래에서 올라오며 접근.
    """
    if g is None or g < 5:
        return np.nan
    p = xyz[: g + 1]
    s = np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)[::-1])
    j = int(np.searchsorted(s, dist))
    if j >= len(s):
        return np.nan
    a = p[g] - p[g - j - 1]
    n = np.linalg.norm(a)
    return float(np.degrees(np.arcsin(np.clip(-a[2] / n, -1, 1)))) if n > 0.03 else np.nan


def align_episode(xyz: np.ndarray, closed: np.ndarray, n_approach=24, n_after=8, min_pull=0.02,
                  allow_contact=False):
    """잡는 순간의 위치를 원점으로, 당기는 방향을 -x축으로 맞춘 궤적.

    반환: dict(approach=(n_approach,3), after=(n_after,3), grasp_idx, pull_m, mode) 또는 None.
    mode='grasp'는 첫 잡기 기준, mode='contact'는 잡기가 전혀 없을 때(allow_contact=True) 가장 멀리 나간 지점 기준.
    서랍 위치가 장면마다 달라서, 이렇게 맞추지 않으면 '전략'이 아니라 '서랍 위치'로 군집이 생긴다.
    """
    idx = np.where(closed)[0]
    mode = "grasp"
    if len(idx) and 3 <= idx[0] <= len(xyz) - 3:
        g = int(idx[0])
    elif allow_contact and len(idx) == 0:
        g, mode = contact_index(xyz), "contact"
        if g is None or g < 3 or g > len(xyz) - 3:
            return None
    else:
        return None
    p = xyz - xyz[g]
    pull = p[-1, :2]
    pull_m = float(np.linalg.norm(pull))
    if pull_m < min_pull:                       # 당긴 흔적이 거의 없으면 접근 방향으로 대신 정렬
        ref = -p[0, :2]
        if np.linalg.norm(ref) < 1e-6:
            return None
        theta = np.arctan2(ref[1], ref[0])
        rot = 0.0 - theta                        # 접근 방향을 +x로
    else:
        theta = np.arctan2(pull[1], pull[0])
        rot = np.pi - theta                      # 당기는 방향을 -x로
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q = p @ R.T
    return dict(approach=resample_by_arclength(q[: g + 1], n_approach),
                after=resample_by_arclength(q[g:], n_after),
                grasp_idx=int(g), pull_m=pull_m, mode=mode,
                origin=xyz[g].copy(), rot=float(np.arctan2(np.sin(rot), np.cos(rot))))   # 원래 좌표 = q @ R(rot) + origin


def align_pick_place(xyz: np.ndarray, closed: np.ndarray, n_approach=24, n_after=12, min_move=0.03):
    """넣기(pick-and-place) 시연: 잡는 위치를 원점으로, 옮기는 방향(잡기 → 놓기)을 +x축으로 맞춘 궤적.

    놓기 = 잡은 뒤 gripper가 처음 열리는 프레임 (끝까지 닫혀 있으면 마지막 프레임).
    옮긴 거리가 min_move(m)보다 짧으면 접근 방향을 +x로 맞춘다.
    반환: dict(approach=(n_approach,3), after=(n_after,3), grasp_idx, release_idx, move_m, mode) 또는 None.
    """
    idx = np.where(closed)[0]
    if not len(idx) or not (3 <= idx[0] <= len(xyz) - 3):
        return None
    g = int(idx[0])
    opened = np.where(~closed[g:])[0]
    r = int(g + opened[0]) if len(opened) else len(xyz) - 1
    p = xyz - xyz[g]
    mv = p[r, :2]
    move_m = float(np.linalg.norm(mv))
    if move_m >= min_move:
        rot = -np.arctan2(mv[1], mv[0])          # 옮기는 방향을 +x로
    else:
        ref = -p[0, :2]
        if np.linalg.norm(ref) < 1e-6:
            return None
        rot = -np.arctan2(ref[1], ref[0])        # 접근 방향을 +x로
    c, s = np.cos(rot), np.sin(rot)
    q = p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    return dict(approach=resample_by_arclength(q[: g + 1], n_approach),
                after=resample_by_arclength(q[g: r + 1], n_after),
                grasp_idx=g, release_idx=r, move_m=move_m, mode="grasp",
                origin=xyz[g].copy(), rot=float(np.arctan2(np.sin(rot), np.cos(rot))))


# ---------------------------------------------------------------- 장소 이름 가리기 (그림·웹 공용)
ADDRESS_LIKE = r"^\d|\bapt\b|apartment|'s\s|\bhome\b|\bhouse\b|\bplace\b"   # 주소·개인 공간처럼 보이는 이름


def masked_site_names(names, label="비공개 장소 {i}") -> dict:
    """주소처럼 보이는 수집 장소 이름 → '비공개 장소 n' 표. 번호는 전체 시연 수가 많은 순(같으면 이름 순)."""
    import re
    from collections import Counter
    c = Counter(str(s) for s in names)
    mapping, k = {}, 0
    for s in sorted(c, key=lambda x: (-c[x], x)):
        if re.search(ADDRESS_LIKE, s.lower()):
            k += 1
            mapping[s] = label.format(i=k)
    return mapping


# ---------------------------------------------------------------- clustering (numpy k-means)
def kmeans(X: np.ndarray, k: int, n_init=10, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    for _ in range(n_init):
        C = X[rng.integers(len(X))][None]
        for _ in range(1, k):                       # k-means++ 초기화
            d2 = np.min(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
            C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
            Cn = np.stack([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(Cn, C):
                break
            C = Cn
        inertia = float(((X - C[lab]) ** 2).sum())
        if inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def silhouette(X: np.ndarray, lab: np.ndarray, max_n=2000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_n, len(X)), replace=False)
    Xs, ls = X[idx], lab[idx]
    D = np.sqrt(((Xs[:, None] - Xs[None]) ** 2).sum(-1))
    s = []
    for i in range(len(Xs)):
        same = ls == ls[i]
        if same.sum() <= 1:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, ls == j].mean() for j in np.unique(ls) if j != ls[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def choose_k(X: np.ndarray, ks=(2, 3, 4, 5, 6), seed=0, fixed_k: int | None = None):
    """silhouette이 가장 높은 k를 고른다 (fixed_k를 주면 그 k를 쓴다).

    반환: (k, labels, centers, score, scores_by_k)
    주의: silhouette은 작은 군집을 큰 군집에 합치는 쪽을 선호하는 경향이 있어서,
    드문 전략을 찾으려면 scores_by_k를 보고 k를 직접 정해 보는 것이 좋다.
    """
    results = {}
    for k in ks:
        if len(X) <= k:
            continue
        lab, C = kmeans(X, k, seed=seed)
        results[k] = (lab, C, silhouette(X, lab, seed=seed))
    scores = {k: round(v[2], 3) for k, v in results.items()}
    if fixed_k is not None:
        if fixed_k not in results:
            lab, C = kmeans(X, fixed_k, seed=seed)
            results[fixed_k] = (lab, C, silhouette(X, lab, seed=seed))
        k = fixed_k
    else:
        k = max(results, key=lambda kk: results[kk][2])
    lab, C, sc = results[k]
    return k, lab, C, sc, scores
