"""Compare coordinate routing and three MLP depths on the same reviewed team folds."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch

from m20_team_mirror_compare import fit_seed, load_coordinates, summarize

ARCHITECTURES = ((128,), (128, 64), (128, 64, 32))
POLICIES = ("현행식 좌우 보정", "양방향 혼합")
VARIANTS = ("original", "mirrored")


def orientation_mask(path, shape):
    """Approximate the browser vote on legacy labels from sampled frames."""
    votes = defaultdict(lambda: deque(maxlen=7))
    last = {}
    result = {variant: [] for variant in VARIANTS}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            variant = row["variant"]
            key = row["origin_id"], variant
            now = float(row["t"])
            if now - last.get(key, -np.inf) > 1:
                votes[key].clear()
            if row["detected"] == "1":
                if row["mp_hand"] not in {"Left", "Right"}:
                    raise ValueError(f"손 방향이 비어 있습니다: {key} {now}")
                # Legacy Python reports Left for an actual right hand on unmirrored input.
                votes[key].append(row["mp_hand"] == "Left")
                last[key] = now
            result[variant].append(2 * sum(votes[key]) > len(votes[key]))
    mask = np.array([result[variant] for variant in VARIANTS], dtype=bool)
    if mask.shape != shape:
        raise ValueError("좌표 배열과 손 방향 마스크 크기가 다릅니다.")
    return mask


def flip_coordinates(vectors, mask):
    result = vectors.copy()
    result[mask, 0::3] *= -1
    return result


def clip_flip_mask(path, clips):
    with path.open(encoding="utf-8-sig", newline="") as file:
        mapping = {f"{row['person']}_{row['cond']}": bool(int(row["flip_x"]))
                   for row in csv.DictReader(file)}
    original = np.array([mapping[clip] for clip in clips])
    return np.stack((original, ~original))


def architecture_name(widths):
    return "→".join(map(str, (63, *widths, 24)))


def run(policy, widths, seed, data, training_vectors):
    result = fit_seed(
        seed, data, add_mirror=policy == POLICIES[1], widths=widths,
        training_vectors=training_vectors,
    )
    print(f"{policy} {architecture_name(widths)} · 시드 {seed} 완료", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=Path("양손_파일럿/밝음_24자모/좌표.csv"))
    parser.add_argument("--team-mapping", type=Path, default=Path("map_all.csv"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    mixed = load_coordinates(args.coordinates)
    vectors, valid, truth, groups, clips = mixed
    expected = clip_flip_mask(args.team_mapping, clips)
    routed = orientation_mask(args.coordinates, valid.shape)
    canonical = flip_coordinates(vectors, routed), valid, truth, groups, clips
    canonical_training = flip_coordinates(vectors, expected)
    print(f"공통 시험 후보 {len(truth)}시각 · 원본 검출 {valid[0].sum()} · 반전 검출 {valid[1].sum()}")
    print("좌우 보정 판정과 기존 촬영 기록의 일치:", {
        variant: f"{int(((orientation == flags) & detected).sum())}/{detected.sum()}"
        for variant, orientation, flags, detected in zip(VARIANTS, routed, expected, valid, strict=True)
    }, flush=True)
    for widths in ARCHITECTURES:
        dimensions = (63, *widths, 24)
        parameters = sum((inputs + 1) * outputs for inputs, outputs in zip(dimensions, dimensions[1:]))
        print(f"{architecture_name(widths)}: {parameters} 파라미터", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = {}
        for policy, widths, seed in product(POLICIES, ARCHITECTURES, (0, 1, 2)):
            data = canonical if policy == POLICIES[0] else mixed
            training = canonical_training if policy == POLICIES[0] else None
            pending[policy, widths, seed] = pool.submit(run, policy, widths, seed, data, training)
        for policy, widths in product(POLICIES, ARCHITECTURES):
            data = canonical if policy == POLICIES[0] else mixed
            results = [pending[policy, widths, seed].result() for seed in (0, 1, 2)]
            summarize(f"{policy} · {architecture_name(widths)}", results, data)


if __name__ == "__main__":
    main()
