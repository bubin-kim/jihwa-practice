"""Compare three YouTube label policies using the m15 MLP and fixed team folds.

Run from the project root: .venv/bin/python m19_yt_human_review.py
"""

import argparse
import csv
import itertools
import re
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from m15_mlp import f1s, train

JAMO = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ"
J = {jamo: index for index, jamo in enumerate(JAMO)}
FOCUS = "ㅓㅕㅅㅠ"
PEOPLE = "ABCDE"
CONDITIONS = ("기존", "X 제외", "수정 시간 반영")
REVIEW_MARK = "확인(O/X)"
REVIEW_NOTE = "X면: 맞는 자모 또는 시간"
TIME_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*~\s*(\d+(?:\.\d+)?)")


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def segment_key(clip, jamo, row):
    return unicodedata.normalize("NFC", clip), jamo, Decimal(row["t_start"]), Decimal(row["t_end"])


def load_review(path):
    blank = read_rows("yt_check_82.csv")
    checked = read_rows(path)
    review = {}
    for before, after in zip(blank, checked, strict=True):
        original = segment_key(before["구간"], before["자모"], before)
        reviewed = segment_key(after["구간"], after["자모"], after)
        if (
            original != reviewed
            or before["행"] != after["행"]
            or before["방향"] != after["방향"]
            or Decimal(before["신뢰"]) != Decimal(after["신뢰"])
            or after[REVIEW_MARK] not in {"O", "X"}
            or original in review
        ):
            raise ValueError(f"기존 검수표와 불일치하거나 판정이 잘못된 행: {after['행']}")
        review[original] = after
    return review


def select_interval(review, draft, start, end):
    if review is None:
        return "미검수", (start, end)
    if review[REVIEW_MARK] == "O":
        return "O 유지", (start, end)
    match = TIME_RANGE.fullmatch(review[REVIEW_NOTE].strip())
    if match is None:
        return "X 제외", None
    left, right = map(float, match.groups())
    overlaps = any(
        other["jamo"] != review["자모"]
        and left < float(other["t_end"])
        and right > float(other["t_start"])
        for other in draft
    )
    if not start <= left < right <= end or overlaps:
        return "X 시간 확인 대기", None
    return "X 시간 수정", (left, right)


def window_mask(times, interval):
    start, end = interval
    margin = min(.15, .15 * (end - start))
    return (start + margin <= times) & (times <= end - margin)


def load_youtube(review):
    features = {name: [] for name in CONDITIONS}
    labels = {name: [] for name in CONDITIONS}
    audit = []
    matched = set()
    for path in sorted(Path("yt_draft").glob("*.csv")):
        clip = path.stem
        with open(Path("yt_lm", f"YT_{clip}.csv"), encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            next(reader)
            detected = [row for row in reader if row[4] != "0"]
        times = np.array([float(row[3]) for row in detected])
        xy = np.array([[float(value) for value in row[8:]] for row in detected], dtype=np.float32)
        draft = read_rows(path)
        for row in draft:
            jamo = row["jamo"]
            key = segment_key(clip, jamo, row)
            if key in matched:
                raise ValueError(f"중복 검수 구간: {key}")
            entry = review.get(key)
            if entry:
                matched.add(key)
            start, end = map(float, key[2:])
            status, interval = select_interval(entry, draft, start, end)
            original = window_mask(times, (start, end))
            excluded = np.zeros(len(times), dtype=bool) if status.startswith("X") else original
            revised = window_mask(times, interval) if interval else excluded
            for name, mask in zip(CONDITIONS, (original, excluded, revised), strict=True):
                frames = xy[mask]
                if row["방향"].startswith("좌우"):
                    frames[:, 0::3] *= -1
                features[name].append(frames)
                labels[name].extend([J[jamo]] * len(frames))
            audit.append({
                "검수행": entry["행"] if entry else "",
                "구간": key[0],
                "자모": jamo,
                "방향": row["방향"],
                "판정": status,
                "기존_시작": start,
                "기존_끝": end,
                "반영_시작": interval[0] if interval else "",
                "반영_끝": interval[1] if interval else "",
                "기존_프레임": int(original.sum()),
                "X제외_프레임": int(excluded.sum()),
                "시간반영_프레임": int(revised.sum()),
                "검수메모": entry[REVIEW_NOTE] if entry else "",
            })
    if unmatched := review.keys() - matched:
        raise ValueError(f"유튜브 초안에 없는 검수 구간: {sorted(unmatched)}")
    return {name: (np.concatenate(features[name]), np.array(labels[name])) for name in CONDITIONS}, audit


def coordinates(rows):
    columns = [f"{axis}{index}" for index in range(21) for axis in "xyz"]
    return np.array([[float(row[column]) for column in columns] for row in rows], dtype=np.float32)


def run_seed(name, seed, team, extra):
    xt, yt, people, verified = team
    xe, ye = extra
    predictions = np.empty_like(yt)
    epochs = []
    for index, person in enumerate(PEOPLE):
        val_person = PEOPLE[(index + 1) % len(PEOPLE)]
        training = ~np.isin(people, [person, val_person])
        validation = people == val_person
        test = people == person
        model, mean, std, best_epoch = train(
            np.vstack([xt[training], xe]),
            np.concatenate([yt[training], ye]),
            seed, 300, xt[validation], yt[validation],
        )
        with torch.no_grad():
            predictions[test] = model(torch.tensor((xt[test] - mean) / std)).argmax(1).numpy()
        epochs.append(best_epoch)
    scores = {}
    for label, mask in (("전체", np.ones(len(yt), dtype=bool)), ("검수", verified)):
        actual, predicted = yt[mask], predictions[mask]
        confusion = np.zeros((len(JAMO), len(JAMO)), dtype=int)
        np.add.at(confusion, (actual, predicted), 1)
        scores[label] = ((actual == predicted).mean(), f1s(actual, predicted), confusion)
    print(f"{name} · 시드 {seed} 완료 · 검수 정확도 {scores['검수'][0]:.4f}", flush=True)
    return scores, epochs


def summarize(name, runs):
    print(f"[{name}] 선택 epoch 중앙값 {int(np.median([epoch for _, epochs in runs for epoch in epochs]))}")
    for subset in ("전체", "검수"):
        accuracies, f1, confusion = zip(*(scores[subset] for scores, _ in runs), strict=True)
        per_class = np.mean(f1, axis=0)
        summed = np.sum(confusion, axis=0)
        print(f"  {subset} 정확도 {np.mean(accuracies):.4f} · 시드 {[round(x, 4) for x in accuracies]} · macro-F1 {per_class.mean():.4f}")
        print("  자모별 F1:", " ".join(f"{jamo}={per_class[J[jamo]]:.3f}" for jamo in JAMO))
        print("  혼동 (시드 합산):", " ".join(
            f"{a}→{b}={summed[J[a], J[b]]}/{summed[J[a]].sum()}"
            for a, b in ("ㅓㅕ", "ㅕㅓ", "ㅅㅠ", "ㅠㅅ")
        ), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", default="yt_check_82_review_20261209.csv")
    parser.add_argument("--audit", type=Path, default=Path("m19_yt_review_audit.csv"))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    youtube, audit = load_youtube(load_review(args.review))
    with args.audit.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    print("구간 상태:", dict(Counter(row["판정"] for row in audit)))
    for name, (_, y) in youtube.items():
        print(f"{name}: 유튜브 {len(y)}프레임", {jamo: int((y == J[jamo]).sum()) for jamo in FOCUS})
    if args.audit_only:
        return

    rows = read_rows("dataset_bright_orig.csv")
    team = (
        coordinates(rows),
        np.array([J[row["jamo"]] for row in rows]),
        np.array([row["person"] for row in rows]),
        np.array([row["verified"] == "1" for row in rows]),
    )
    mixed = read_rows("unified.csv")
    front = [row for row in mixed if row["source"] == "varzero_front"]
    aihub = [row for row in mixed if row["source"] == "aihub"]
    xa = coordinates(aihub)
    xa[:, 0::3] *= -1
    xf = coordinates(front)
    yf = [J[row["label"]] for row in front]
    ya = [J[row["label"]] for row in aihub]
    print(f"팀 {len(rows)}프레임 중 사람 검수 {team[3].sum()}프레임 · 정면 {len(front)} · AI Hub {len(aihub)}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = {}
        for name, seed in itertools.product(CONDITIONS, (0, 1, 2)):
            xy, yy = youtube[name]
            extra = np.vstack([xf, xy, xa]), np.concatenate([yf, yy, ya])
            pending[name, seed] = pool.submit(run_seed, name, seed, team, extra)
        for name in CONDITIONS:
            summarize(name, [pending[name, seed].result() for seed in (0, 1, 2)])


if __name__ == "__main__":
    main()
