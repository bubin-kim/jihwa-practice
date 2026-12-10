"""Compare original-only and mirrored landmark training on reviewed team clips."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import groupby, product
from pathlib import Path

import numpy as np
import torch

from m15_mlp import DEFAULT_WIDTHS, f1s, train

JAMO = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ"
CLASSES = {jamo: index for index, jamo in enumerate(JAMO)}
FOCUS = "ㅓㅕㅅㅠ"
PEOPLE = tuple(f"team:{person}" for person in "ABCDE")
VARIANTS = ("original", "mirrored")
CONDITIONS = ("원본만 학습", "원본+반전 학습")


def load_coordinates(path):
    columns = [f"{axis}{index}" for index in range(21) for axis in "xyz"]
    metadata = []
    features = []
    detected = []
    sequences = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for key, pair in groupby(reader, lambda row: (row["origin_id"], row["frame"])):
            if key in sequences:
                raise ValueError(f"영상 프레임 중복: {key}")
            sequences.add(key)
            original, mirrored = list(pair)
            if (original["variant"], mirrored["variant"]) != VARIANTS or any(
                original[field] != mirrored[field]
                for field in ("t", "group_id", "review_id", "jamo", "original_hand")
            ):
                raise ValueError(f"원본과 반전의 라벨·시각이 다릅니다: {key}")
            metadata.append((original["group_id"], CLASSES[original["jamo"]], key[0]))
            valid = [row["detected"] == "1" for row in (original, mirrored)]
            features.append([
                [float(row[column]) for column in columns] if found else [0.0] * len(columns)
                for row, found in zip((original, mirrored), valid, strict=True)
            ])
            detected.append(valid)
    groups, labels, clips = map(np.array, zip(*metadata, strict=True))
    vectors = np.asarray(features, dtype=np.float32).transpose(1, 0, 2)
    valid = np.asarray(detected, dtype=bool).T
    if not np.isfinite(vectors).all() or set(groups) != set(PEOPLE):
        raise ValueError("좌표 또는 팀원 그룹을 확인하세요.")
    return vectors, valid, labels.astype(int), groups, clips


def fit_seed(seed, data, *, add_mirror, widths=DEFAULT_WIDTHS, training_vectors=None):
    vectors, valid, truth, groups, _ = data
    if training_vectors is None:
        training_vectors = vectors
    predictions = np.full((2, len(truth)), -1, dtype=int)
    epochs = []
    for index, held_out in enumerate(PEOPLE):
        validation_group = PEOPLE[(index + 1) % len(PEOPLE)]
        training_groups = ~np.isin(groups, [held_out, validation_group])
        validation = (groups == validation_group) & valid[0]
        fit_original = training_groups & valid[0]
        fit_mirrored = training_groups & valid[1]
        xt, yt = training_vectors[0, fit_original], truth[fit_original]
        if add_mirror:
            xt = np.concatenate((xt, training_vectors[1, fit_mirrored]))
            yt = np.concatenate((yt, truth[fit_mirrored]))
        if len(set(yt)) != len(JAMO) or not validation.any():
            raise ValueError(f"학습 자모 또는 검증 프레임 부족: {held_out}, {validation_group}")
        model, mean, std, epoch = train(
            xt, yt, seed, 300, vectors[0, validation], truth[validation], widths=widths,
        )
        epochs.append(epoch)
        for variant in range(2):
            test = (groups == held_out) & valid[variant]
            with torch.no_grad():
                normalized = (vectors[variant, test] - mean) / std
                predictions[variant, test] = model(torch.from_numpy(normalized)).argmax(1).numpy()
    return predictions, epochs


def compare_seed(condition, seed, data):
    result = fit_seed(seed, data, add_mirror=condition == CONDITIONS[1])
    print(f"{condition} · 시드 {seed} 완료", flush=True)
    return result


def summarize(condition, runs, data):
    _, valid, truth, groups, clips = data
    predictions = np.stack([result[0] for result in runs])
    epoch = int(np.median([epoch for _, epochs in runs for epoch in epochs]))
    print(f"[{condition}] 선택 epoch 중앙값 {epoch}")
    for v, name in enumerate(("시험 원본", "시험 반전본")):
        guessed = predictions[:, v]
        hits = guessed == truth
        scores = hits.mean(axis=1)
        recall_including_misses = float(hits.mean())
        conditional_accuracy = hits[:, valid[v]].mean()
        per_class = np.mean([f1s(truth, outcome) for outcome in guessed], axis=0)
        print(f"  {name}: 전체 프레임 정확도 {recall_including_misses:.4f} "
              f"(시드 {[round(float(value), 4) for value in scores]}) · "
              f"검출분 정확도 {conditional_accuracy:.4f} · macro-F1 {per_class.mean():.4f}")
        print("  자모별 F1:", " ".join(f"{jamo}={per_class[CLASSES[jamo]]:.3f}" for jamo in JAMO))
        print("  혼동 (시드 합계):", " ".join(
            f"{a}→{b}={int(((truth == CLASSES[a]) & (guessed == CLASSES[b])).sum())}/{int((truth == CLASSES[a]).sum()) * len(guessed)}"
            for a, b in ("ㅓㅕ", "ㅕㅓ", "ㅅㅠ", "ㅠㅅ")
        ))
        print("  사람별 정확도:", " ".join(
            f"{person}={hits[:, groups == person].mean():.1%}({int((groups == person).sum())})"
            for person in PEOPLE
        ))
    right_only = clips == "D_실내밝음"
    print(f"  D 실내 오른손 원본: {(predictions[:, 0, right_only] == truth[right_only]).mean():.4f} "
          f"({int(right_only.sum())}프레임, 1명·4자모)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=Path("양손_파일럿/밝음_24자모/좌표.csv"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = load_coordinates(args.coordinates)
    _, valid, truth, _, _ = data
    print(f"공통 시험 후보 {len(truth)}시각 · 원본 검출 {valid[0].sum()} · "
          f"반전 검출 {valid[1].sum()} · 양쪽 검출 {(valid[0] & valid[1]).sum()}", flush=True)
    print("원본 검출 자모별 프레임:", {jamo: int((valid[0] & (truth == CLASSES[jamo])).sum()) for jamo in FOCUS}, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = {job: pool.submit(compare_seed, *job, data)
                   for job in product(CONDITIONS, (0, 1, 2))}
        for condition in CONDITIONS:
            summarize(condition, [pending[condition, seed].result() for seed in (0, 1, 2)], data)


if __name__ == "__main__":
    main()
