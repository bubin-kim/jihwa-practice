"""Create local review CSVs and a VARZero gallery from prepared source data."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from html import escape
import os
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
JAMO = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ"
FOCUS = set("ㅓㅕㅅㅠ")
FIELDS = (
    "검수ID", "출처", "묶음ID", "원본ID", "순번", "우선순위", "검수상태",
    "후보자모", "후보시작초", "후보끝초", "후보손", "원본", "확인자료",
    "기존근거", "정정자모", "정정시작초", "정정끝초", "정정손", "검수자", "메모",
)


def nfc(value):
    return normalize("NFC", value)


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def use_path(path):
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def video_paths(folder):
    return {nfc(path.stem).rstrip("_"): path for path in folder.glob("*.mp4")}


def review_row(source, media, group, slot, path, jamo, *, sheet=None, start="", end="",
               hand="", status="pending", priority=None, evidence="", reviewer="", note=""):
    return {
        "검수ID": f"{source}:{media}:{slot}",
        "출처": source,
        "묶음ID": group,
        "원본ID": media,
        "순번": slot,
        "우선순위": priority or ("1" if jamo in FOCUS else "2"),
        "검수상태": status,
        "후보자모": jamo,
        "후보시작초": start,
        "후보끝초": end,
        "후보손": hand,
        "원본": use_path(path),
        "확인자료": use_path(sheet) if sheet else "",
        "기존근거": evidence,
        "검수자": reviewer,
        "메모": note,
    }


def review_sheet(source, clip):
    return ROOT / "review_landmarks" / source / "segments" / clip


def team_rows():
    videos = video_paths(ROOT / "팀원영상")
    drafts = defaultdict(list)
    for file in ("labels_draft_bright.csv", "labels_draft_dark.csv"):
        for row in read_rows(file):
            drafts[row["person"], row["cond"]].append(row)
    for media in read_rows("map_all.csv"):
        person, condition = media["person"], media["cond"]
        clip = f"{person}_{condition}"
        label_file = Path("labels", f"{clip}.csv")
        confirmed = (ROOT / label_file).is_file()
        labels = read_rows(label_file) if confirmed else drafts[person, condition]
        path = videos[nfc(Path(media["path"]).stem).replace("야외", "실외")]
        for label in labels:
            jamo = label["jamo"]
            if label["in_24"] == "1" and jamo in JAMO:
                yield review_row(
                    "team", clip, f"team:{person}", int(label["idx"]), path, jamo,
                    sheet=review_sheet("team", clip), start=label["t_start"], end=label["t_end"],
                    hand="R" if clip == "D_실내밝음" else "?",
                    status="confirmed" if confirmed else "pending",
                    evidence=f"{label_file} · {label['source']}" if confirmed else label["source"],
                    reviewer="기존 사람 검수" if confirmed else "",
                    note="기존 기록상 오른손. 원본 방향 확인." if clip == "D_실내밝음" else "",
                )


def aihub_rows(aihub):
    videos = {}
    for crowd in ("01", "02", "03"):
        videos.update(video_paths(aihub / crowd))
    reviewed = set((ROOT / "aihub_labeled.txt").read_text().split())
    for label_file in sorted((ROOT / "labels_aihub").glob("*.csv")):
        clip = label_file.stem
        draft_file = Path("labels_aihub_draft", label_file.name)
        drafts = (
            {row["idx"]: row for row in read_rows(draft_file)}
            if (ROOT / draft_file).is_file() else {}
        )
        for original in read_rows(label_file):
            jamo, slot = original["jamo"], original["idx"]
            if jamo not in JAMO:
                continue
            manual = clip in reviewed and bool(original["t_start"].strip())
            draft = drafts.get(slot)
            assert draft is None or draft["jamo"] == jamo, (clip, slot)
            start = original["t_start"] if manual else draft["t_start"] if draft else ""
            evidence = (
                "기존 사람 기록 · 시작만" if manual
                else "단어에서 분리한 자모 초안" if draft
                else "단어의 자모 순서 · 원본 시각 확인"
            )
            yield review_row(
                "aihub", clip, f"aihub:{clip}", int(slot), videos[clip], jamo,
                sheet=review_sheet("aihub", clip), start=start, hand="R",
                evidence=evidence, note="안정 자세가 끝나는 시각을 확인하세요.",
            )


def youtube_rows():
    videos = video_paths(ROOT / "유튜브영상")
    review_pages = {
        row["행"]: int(row["페이지"])
        for row in read_rows("review_landmarks/youtube/review_82/index.csv")
    }
    slots = defaultdict(int)
    for row in read_rows("m19_yt_review_audit.csv"):
        clip = nfc(row["구간"])
        group = re.split(r"_c\d+_", clip, maxsplit=1)[0]
        slots[clip] += 1
        decision = row["판정"]
        accepted = decision == "O 유지"
        status = "confirmed" if accepted else "exclude" if decision == "X 제외" else "pending"
        start = row["반영_시작"] or row["기존_시작"]
        end = row["반영_끝"] or row["기존_끝"]
        page = review_pages.get(row["검수행"])
        sheet = (
            ROOT / "review_landmarks" / "youtube" / "review_82" / f"{page:02d}.jpg"
            if page else review_sheet("youtube", clip)
        )
        evidence = f"82구간 검수 {row['검수행']}번 · {decision}" if page else "자동 초안"
        note = row["검수메모"]
        if decision == "X 시간 수정":
            note = f"수정 시각 후보 {note} · 원래 {row['기존_시작']}~{row['기존_끝']}초"
        yield review_row(
            "youtube", clip, f"youtube:{group}", slots[clip], videos[clip], row["자모"],
            sheet=sheet, start=start, end=end,
            hand="?" if accepted else "R" if row["방향"].startswith("좌우") else "L",
            status=status, evidence=evidence, reviewer="기존 사람 검수" if status != "pending" else "",
            note=note,
        )


def varzero_rows():
    photos = defaultdict(list)
    for folder in ("VARzero", "vz50"):
        for path in sorted((ROOT / folder).glob("*/*")):
            if path.parent.name in JAMO and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                photos[sha256(path.read_bytes()).hexdigest()].append(path)
    for digest, matches in photos.items():
        path, *duplicates = matches
        tags = {match.parent.name for match in matches}
        jamo = path.parent.name
        evidence = "팀 선별 정면 후보" if path.parent.parent.name == "VARzero" else "전체 각도 후보"
        note = "동일 파일 경로 " + " | ".join(map(use_path, duplicates)) if duplicates else ""
        if len(tags) > 1:
            evidence += " · 동일 이미지의 후보 자모 충돌"
        yield review_row(
            "varzero", digest[:16], "varzero:inseok", 1, path, jamo,
            priority="1" if path.parent.parent.name == "VARzero" or jamo in FOCUS else "2",
            evidence=evidence, hand="?", note=note,
        )


def write_gallery(path, rows):
    sections = []
    for jamo in JAMO:
        cards = []
        for row in rows:
            if row["후보자모"] != jamo:
                continue
            image = quote(os.path.relpath(ROOT / row["원본"], path.parent))
            key = escape(row["검수ID"])
            evidence = escape(row["기존근거"])
            cards.append(
                f'<figure><a href="{image}"><img loading="lazy" src="{image}" alt="{jamo} 후보"></a>'
                f"<figcaption><code>{key}</code><br>{evidence}</figcaption></figure>"
            )
        sections.append(f'<section id="u{ord(jamo):x}"><h2>{jamo} · {len(cards)}장</h2><div>{"".join(cards)}</div></section>')
    nav = " ".join(f'<a href="#u{ord(jamo):x}">{jamo}</a>' for jamo in JAMO)
    path.write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>VARZero 자모 검수</title><style>'
        'body{font:16px system-ui,sans-serif;margin:24px;color:#1c2730}nav{display:flex;flex-wrap:wrap;gap:12px}'
        'section>div{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:16px}'
        'figure{margin:0}img{width:100%;height:155px;object-fit:contain;background:#f2f4f5}'
        'figcaption{font-size:12px;overflow-wrap:anywhere}section{margin-top:36px}</style>'
        '<h1>VARZero 자모 검수</h1><p>사진을 클릭하면 원본이 열립니다. 검수ID로 CSV 행을 찾을 수 있습니다.</p>'
        f'<nav aria-label="자모">{nav}</nav>{"".join(sections)}</html>',
        encoding="utf-8",
    )


def validate(rows):
    seen = set()
    for row in rows:
        key = row["검수ID"]
        if key in seen:
            raise ValueError(f"중복 검수ID: {key}")
        seen.add(key)
        for field in ("원본", "확인자료"):
            if row[field] and not (ROOT / row[field]).exists():
                raise FileNotFoundError(f"{key} {field}: {row[field]}")
        if row["검수상태"] == "confirmed" and not (
            row["검수자"] and Decimal(row["후보시작초"]) < Decimal(row["후보끝초"])
        ):
            raise ValueError(f"기존 검수 정보 불완전: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "라벨검수")
    parser.add_argument(
        "--aihub", type=Path,
        default=Path.home() / "Downloads/수어 영상/1.Training/01_crowd_video",
    )
    args = parser.parse_args()
    sources = {
        "팀원": list(team_rows()),
        "AI_Hub": list(aihub_rows(args.aihub)),
        "VARZero": list(varzero_rows()),
        "유튜브": list(youtube_rows()),
    }
    for rows in sources.values():
        validate(rows)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in sources.items():
        rows.sort(key=lambda row: (
            row["검수상태"] != "pending", row["우선순위"],
            row["후보자모"] if name == "VARZero" else row["원본ID"],
            row["순번"],
        ))
        with (args.out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        counts = {status: sum(row["검수상태"] == status for row in rows)
                  for status in ("pending", "confirmed", "exclude")}
        print(f"{name}: 총 {len(rows)}행 {counts}")
    write_gallery(args.out / "VARZero_사진.html", sources["VARZero"])


if __name__ == "__main__":
    main()
