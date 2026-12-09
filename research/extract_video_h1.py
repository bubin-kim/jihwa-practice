"""영상 → MediaPipe 손 좌표 CSV (팀원 공용 추출 코드).

사용:
    python extract_video.py 영상.MOV --person A --cond 실내밝음
    python extract_video.py 영상.MOV --person A --cond 실외어둠 --fps 10 --out landmarks_out

결과: <out>/<person>_<cond>.csv  (샘플한 프레임마다 한 줄)
  person, cond, video, t(초), n_hands, hand, score, size_px, x0 y0 z0 … x20 y20 z20 (63개)
  - 손을 못 찾은 프레임도 한 줄 남긴다(n_hands=0, 좌표는 빈칸).
  - 사진·영상 프레임은 어디에도 저장하지 않는다 (얼굴 보호). 이 CSV만 공유한다.

정한 규칙 (pilot_landmarks.py와 같은 방식 — 공개 데이터와 같은 숫자 체계를 쓰기 위해):
  - 프레임을 한 장씩 독립적으로 검출 (static_image_mode=True), conf 0.3 → 실패 시 0.1로 1회 재시도
  - 좌표는 픽셀로 되돌린 뒤 손목 기준 이동, 손 크기(손목~가장 먼 점)로 나눔
  - 손이 2개 잡히면 화면에서 더 크게 보이는 손(size_px가 큰 쪽) 하나만 저장, n_hands에 2를 기록
  - 시간은 프레임 번호가 아니라 초 단위로 샘플 (영상마다 fps가 24, 60 등으로 다르다)
  - hand는 MediaPipe가 준 값 그대로. 좌우반전이 안 된 영상이면 실제 왼손이 'Right'로 나온다.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

ATTEMPTS = [0.3, 0.1]
COORD_HEADER = [f"{a}{i}" for i in range(21) for a in "xyz"]
HEADER = ["person", "cond", "video", "t", "n_hands", "hand", "score", "size_px"] + COORD_HEADER


def normalize(lm, w, h):
    """pilot_landmarks.normalize와 같은 계산: (feat 63개, size_px)."""
    pts = [(q.x * w, q.y * h, q.z * w) for q in lm.landmark]
    wx, wy, wz = pts[0]
    scale = max(((x - wx) ** 2 + (y - wy) ** 2) ** 0.5 for x, y, _ in pts) or 1
    feat = []
    for x, y, z in pts:
        feat += [(x - wx) / scale, (y - wy) / scale, (z - wz) / scale]
    return feat, scale


def detect(hands_by_conf, rgb):
    """conf 순서대로 시도. 반환: [(feat, size, label, score, 픽셀좌표21개), …] (손마다)"""
    h, w = rgb.shape[:2]
    for hands in hands_by_conf:
        res = hands.process(rgb)
        if res.multi_hand_landmarks:
            out = []
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                feat, size = normalize(lm, w, h)
                c = hd.classification[0]
                px = [(q.x * w, q.y * h) for q in lm.landmark]
                out.append((feat, size, c.label, c.score, px))
            return out
    return []


def make_check(video, meta, fps, rows, path, n_ok=16, n_miss=8):
    """확인용 사진: 맨 위 막대(초록=검출, 빨강=미검출) + 검출 프레임에 뼈대를 그린 손 부분 +
    미검출 프레임 전체. 영상 프레임이 들어가므로(얼굴 포함) 본인 PC에서만 본다."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default()
    for fp in ("/System/Library/Fonts/Supplemental/AppleGothic.ttf",   # macOS
               "C:/Windows/Fonts/malgun.ttf",                          # Windows
               "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):     # Linux
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 18)
            break
    ok = [m for m in meta if m[1] is not None]
    miss = [m for m in meta if m[1] is None]
    pick = lambda L, k: [L[int(j * (len(L) - 1) / max(k - 1, 1))] for j in range(min(k, len(L)))] if L else []
    cap = cv2.VideoCapture(video)
    T, cols = 240, 8
    tiles = []
    for fi, px in pick(ok, n_ok) + pick(miss, n_miss):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        okf, img = cap.read()
        if not okf:
            continue
        t = fi / fps
        if px is not None:
            pts = [(int(x), int(y)) for x, y in px]
            for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                cv2.line(img, pts[a], pts[b], (255, 255, 255), 3)
            for q in pts:
                cv2.circle(img, q, 6, (0, 0, 255), -1)
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            half = int(max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.4)
            cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
            img = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
            img = img[cy:cy + 2 * half, cx:cx + 2 * half]
            tag, col = f"검출 {t:.1f}s", (255, 255, 0)
        else:
            tag, col = f"미검출 {t:.1f}s", (255, 80, 80)
        im = Image.fromarray(cv2.cvtColor(cv2.resize(img, (T, T)), cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, T, 24], fill=(0, 0, 0))
        d.text((6, 2), tag, font=font, fill=col)
        tiles.append(im)
    W = T * cols
    bar_h = 46
    nrows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (W, bar_h + nrows * T), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    n = len(meta)
    for j, (fi, px) in enumerate(meta):
        x0, x1 = int(j * W / n), max(int((j + 1) * W / n), int(j * W / n) + 1)
        d.rectangle([x0, 20, x1, bar_h - 4], fill=(40, 170, 80) if px is not None else (210, 50, 50))
    d.text((6, 0), f"시간 막대: 초록=손 검출, 빨강=미검출 (0~{meta[-1][0] / fps:.0f}초)", font=font, fill=(255, 255, 255))
    for j, im in enumerate(tiles):
        sheet.paste(im, ((j % cols) * T, bar_h + (j // cols) * T))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description="영상에서 MediaPipe 손 좌표 CSV 만들기")
    ap.add_argument("video")
    ap.add_argument("--person", required=True, help="촬영자 구분 (예: A, B …)")
    ap.add_argument("--cond", required=True, help="촬영 조건 (예: 실내밝음)")
    ap.add_argument("--fps", type=float, default=10.0, help="초당 샘플 수 (기본 10)")
    ap.add_argument("--out", default="landmarks_out")
    ap.add_argument("--check", action="store_true",
                    help="확인용 사진 한 장(check_<person>_<cond>.jpg) 저장. 얼굴이 찍히므로 공유 금지")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"영상을 열 수 없음: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / a.fps))
    print(f"{os.path.basename(a.video)}: {fps:.2f}fps, {n_frames}프레임, "
          f"{step}프레임마다 1장 샘플(약 {fps / step:.1f}장/초)")

    hands_by_conf = [
        mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                 min_detection_confidence=c) for c in ATTEMPTS
    ]
    rows, meta, i, t0 = [], [], 0, time.time()
    while cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            found = detect(hands_by_conf, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            t = round(i / fps, 3)
            base = [a.person, a.cond, os.path.basename(a.video), t]
            if found:
                feat, size, label, score, px = max(found, key=lambda f: f[1])
                meta.append((i, px))
                rows.append(base + [len(found), label, round(score, 4), round(size, 1)]
                            + [round(v, 4) for v in feat])
            else:
                meta.append((i, None))
                rows.append(base + [0, "", "", ""] + [""] * 63)
        i += 1

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.person}_{a.cond}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)

    if a.check:
        cp = os.path.join(a.out, f"check_{a.person}_{a.cond}.jpg")
        make_check(a.video, meta, fps, rows, cp)
        print(f"확인용 사진: {cp}  (얼굴 포함 — 공유 금지)")
    det = sum(1 for r in rows if r[4] != 0)
    two = sum(1 for r in rows if r[4] == 2)
    labels = {}
    for r in rows:
        if r[5]:
            labels[r[5]] = labels.get(r[5], 0) + 1
    print(f"저장: {path}")
    print(f"샘플 {len(rows)}장 중 손 검출 {det}장 ({det / max(len(rows), 1):.1%}), "
          f"손 2개 잡힌 프레임 {two}장, MediaPipe 손 라벨 {labels}, 소요 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
