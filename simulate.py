"""
移動ロボットの軌道追従制御シミュレーション（公開用に新規作成したサンプル）

- 差動二輪ロボットの運動学モデル + Pure Pursuit 制御
- 参照軌道: 円軌道（半径 2.0 m）と 8 の字軌道（レムニスケート）を選択可
- 先読み距離を変えた 2 条件を比較し、追従誤差 (RMS / 最大) を出力する

大学の研究コードや研究データは使っていない。公開を前提に一から書いたもの。

使い方:
    python simulate.py                # 円軌道, 既定条件
    python simulate.py --path eight    # 8 の字軌道
    python simulate.py --no-plot       # 図を出さず数値だけ
"""
from __future__ import annotations

import argparse
import math

import numpy as np


# ---------------------------------------------------------------- parameters
DT = 0.05          # [s]  制御周期
DURATION = 30.0    # [s]  シミュレーション時間
V_REF = 0.5        # [m/s] 目標速度
WHEEL_BASE = 0.30  # [m]  車輪間距離（モデル上のパラメータ）


def reference_path(kind: str, n: int = 400):
    """参照軌道の点列 (x, y) を返す。"""
    if kind == "eight":
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x = 2.0 * np.sin(t)
        y = 1.0 * np.sin(2 * t)
    else:  # "circle"
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x = 2.0 * np.cos(t)
        y = 2.0 * np.sin(t)
    return np.column_stack([x, y])


def nearest_index(path: np.ndarray, pos: np.ndarray, start: int) -> int:
    """現在位置に最も近い参照点（閉じた軌道なので探索範囲は周回させる）。"""
    idxs = (start + np.arange(60)) % len(path)
    dists = np.linalg.norm(path[idxs] - pos, axis=1)
    return int(idxs[np.argmin(dists)])


def pure_pursuit(path, state, lookahead: float, start_idx: int):
    """Pure Pursuit: 先読み点への操舵角を返す。state = (x, y, theta)."""
    x, y, theta = state
    idx = nearest_index(path, np.array([x, y]), start_idx)
    # 先読み距離だけ先の点を目標にする（閉じた軌道なので周回させる）
    target = idx
    for step in range(len(path)):
        cand = (idx + step) % len(path)
        if np.linalg.norm(path[cand] - np.array([x, y])) >= lookahead:
            target = cand
            break
    else:
        target = idx
    goal = path[target]
    alpha = math.atan2(goal[1] - y, goal[0] - x) - theta
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
    # 曲率 kappa = 2 sin(alpha) / lookahead ; 角速度 = v * kappa
    omega = V_REF * 2.0 * math.sin(alpha) / lookahead
    return omega, idx, goal


def run(path_kind: str, lookahead: float):
    path = reference_path(path_kind)
    # 初期位置: 参照軌道の開始点から少しずらす（追従の立ち上がりを見るため）
    # 初期向きは軌道の接線方向に合わせる（向きのずれではなく横方向のずれからの復帰を見る）
    theta0 = math.atan2(path[1, 1] - path[0, 1], path[1, 0] - path[0, 0])
    state = np.array([path[0, 0] + 0.5, path[0, 1] + 0.3, theta0])
    idx = 0
    traj, errors, goals = [], [], []
    steps = int(DURATION / DT)
    for _ in range(steps):
        omega, idx, goal = pure_pursuit(path, state, lookahead, idx)
        # 差動二輪の運動学モデルをオイラー法で更新
        x, y, theta = state
        state = np.array([
            x + V_REF * math.cos(theta) * DT,
            y + V_REF * math.sin(theta) * DT,
            theta + omega * DT,
        ])
        traj.append(state.copy())
        goals.append(goal)
        errors.append(float(np.min(np.linalg.norm(path - state[:2], axis=1))))
    traj = np.array(traj)
    errors = np.array(errors)
    return {
        "lookahead": lookahead,
        "trajectory": traj,
        "errors": errors,
        "rms_error": float(np.sqrt(np.mean(errors ** 2))),
        "max_error": float(np.max(errors)),
        "final_error": float(errors[-1]),
        "path": path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="軌道追従制御シミュレーション")
    parser.add_argument("--path", choices=["circle", "eight"], default="circle")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results = [run(args.path, lookahead) for lookahead in (0.3, 0.8)]
    print(f"参照軌道: {args.path} / 目標速度 {V_REF} m/s / 時間 {DURATION} s")
    print(f"{'先読み距離':>10} {'RMS誤差[m]':>12} {'最大誤差[m]':>12} {'最終誤差[m]':>12}")
    for r in results:
        print(f"{r['lookahead']:>10.1f} {r['rms_error']:>12.4f} "
              f"{r['max_error']:>12.4f} {r['final_error']:>12.4f}")

    if args.no_plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    ax.plot(results[0]["path"][:, 0], results[0]["path"][:, 1],
            "--", label="reference")
    for r in results:
        ax.plot(r["trajectory"][:, 0], r["trajectory"][:, 1],
                label=f"lookahead={r['lookahead']} m")
    ax.set_aspect("equal")
    ax.set_title("Trajectory tracking")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    t = np.arange(len(results[0]["errors"])) * DT
    for r in results:
        ax.plot(t, r["errors"], label=f"lookahead={r['lookahead']} m")
    ax.set_title("Tracking error")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("error [m]")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("result.png", dpi=150)
    print("図を result.png に保存しました")


if __name__ == "__main__":
    main()
