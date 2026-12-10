"""Extract matching original and mirrored landmarks in reviewed bright-video segments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import mediapipe as mp

from extract_video_h1 import ATTEMPTS, COORD_HEADER, detect

FOCUS = "ㅓㅕㅅㅠ"
JAMO = set("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ")
VARIANTS = ("original", "mirrored")


@dataclass
class Segment:
    review_id: str
    jamo: str
    start: float
    end: float
    hand: str

    @property
    def stable_span(self):
        end = min(self.end, self.start + 2.5) if self.jamo == "ㅣ" else self.end
        margin = min(0.3, 0.15 * (end - self.start))
        return self.start + margin, end - margin


def load_review(path, classes=FOCUS):
    jobs = {}
    excluded = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            clip = row["원본ID"]
            if row["검수상태"] != "confirmed" or not clip.endswith("밝음") or row["후보자모"] not in classes:
                continue
            review_id = row["검수ID"]
            label = (row["정정자모"] or row["후보자모"]).strip()
            if label not in JAMO:
                excluded.append([review_id, clip, row["후보자모"], label, "기본 자모가 아닌 사람 검수 결과"])
                continue
            start = float(row["정정시작초"] or row["후보시작초"])
            end = float(row["정정끝초"] or row["후보끝초"])
            hand = row["정정손"] or row["후보손"] or "?"
            if not row["검수자"] or not (isfinite(start) and isfinite(end) and 0 <= start < end) or hand not in {"L", "R", "?"}:
                raise ValueError(f"검수자·시각·손 정보를 확인하세요: {review_id}")
            path = Path(row["원본"])
            entry = jobs.setdefault(clip, (path, row["묶음ID"], []))
            if entry[:2] != (path, row["묶음ID"]):
                raise ValueError(f"영상 또는 묶음 ID가 여러 개입니다: {clip}")
            entry[2].append(Segment(review_id, label, start, end, hand))
    for clip, (source, _, segments) in jobs.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        segments.sort(key=lambda segment: segment.start)
        for before, after in zip(segments, segments[1:]):
            if before.end > after.start:
                raise ValueError(f"검수 구간 겹침: {clip} ({before.review_id}, {after.review_id})")
    if not jobs:
        raise ValueError("검수한 밝은 영상의 대상 구간이 없습니다.")
    return jobs, excluded


def extract(job):
    clip, (path, group, segments) = job
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError(f"영상 프레임 속도를 읽을 수 없습니다: {path}")
        step = max(1, round(fps / 10))
        frames = []
        coverage = []
        with ExitStack() as stack:
            detectors = [
                stack.enter_context(mp.solutions.hands.Hands(
                    static_image_mode=True, max_num_hands=1, min_detection_confidence=confidence,
                ))
                for confidence in ATTEMPTS
            ]
            for segment in segments:
                left, right = segment.stable_span
                counts = [0, 0]
                pairs = 0
                samples = 0
                start_frame = max(0, int(left * fps) // step * step)
                end_frame = int(right * fps) + 1
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                    raise RuntimeError(f"영상 위치로 이동할 수 없습니다: {path}")
                for number in range(start_frame, end_frame):
                    if not capture.grab():
                        raise RuntimeError(f"검수 구간을 끝까지 읽을 수 없습니다: {segment.review_id}")
                    time = round(number / fps, 3)
                    if number % step or not left <= time <= right:
                        continue
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise RuntimeError(f"영상 프레임을 읽을 수 없습니다: {clip} {number}")
                    samples += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    detections = []
                    for variant, pixels in zip(VARIANTS, (rgb, cv2.flip(rgb, 1)), strict=True):
                        found = detect(detectors, pixels)
                        prefix = [group, clip, segment.review_id, segment.jamo, segment.hand, number, time, variant]
                        if found:
                            coords, size, reported_hand, score, _ = found[0]
                            frames.append(prefix + [1, reported_hand, score, size, *coords])
                        else:
                            frames.append(prefix + [0, "", "", "", *([""] * len(COORD_HEADER))])
                        detections.append(bool(found))
                    counts = [value + detected for value, detected in zip(counts, detections, strict=True)]
                    pairs += all(detections)
                coverage.append([group, clip, segment.review_id, segment.jamo, segment.hand,
                                 segment.start, segment.end, samples, *counts, pairs])
        return frames, coverage
    finally:
        capture.release()


def write(path, columns, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("라벨검수/팀원.csv"))
    parser.add_argument("--out", type=Path, default=Path("양손_파일럿/밝음_좌표비교"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--all-jamo", action="store_true", help="검수 완료 기본 24자모 모두 처리")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("출력 폴더가 이미 있습니다. 새 --out 경로를 지정하세요.")
    jobs, excluded = load_review(args.review, JAMO if args.all_jamo else FOCUS)
    frames, coverage = [], []
    print(f"{len(jobs)}개 영상 · 채택 {sum(len(job[2]) for job in jobs.values())}구간 · 제외 {len(excluded)}구간", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for file_frames, file_coverage in pool.map(extract, sorted(jobs.items())):
            frames.extend(file_frames)
            coverage.extend(file_coverage)
            print(f"{file_coverage[0][1]}: {sum(row[7] for row in file_coverage)}개 시각 추출 완료", flush=True)
    args.out.mkdir(parents=True)
    write(args.out / "좌표.csv", [
        "group_id", "origin_id", "review_id", "jamo", "original_hand", "frame", "t", "variant",
        "detected", "mp_hand", "score", "size_px", *COORD_HEADER,
    ], frames)
    write(args.out / "구간별_검출.csv", [
        "group_id", "origin_id", "review_id", "jamo", "original_hand", "start", "end",
        "sampled", "original_detected", "mirrored_detected", "both_detected",
    ], coverage)
    write(args.out / "제외_구간.csv", ["review_id", "origin_id", "candidate", "human_note", "reason"], excluded)


if __name__ == "__main__":
    main()
