# 지화 연습 웹앱 (브라우저 단독, 서버 없음)

## 실행 (내 컴퓨터)
1. 터미널에서 이 `app` 폴더로 이동한다 (`cd` 로 app 폴더까지).
2. `python3 -m http.server 8000 --bind 127.0.0.1`
3. 브라우저에서 http://localhost:8000 → "카메라 시작" → 권한 허용. (localhost는 HTTPS 없이도 카메라 허용) 끄기: Ctrl+C

## 배포 (폰에서 쓰려면 HTTPS 필요 — 카메라 권한 조건)
이 폴더 **전체가 곧 배포물**이다(서버 코드 없음, 빌드 없음, 약 22MB). 올리는 것은 앱 파일뿐이며 카메라 영상·학습 영상은 포함되지 않는다.
- 가장 쉬운 방법: Netlify Drop(https://app.netlify.com/drop)에 `app` 폴더를 끌어다 놓으면 HTTPS 주소가 생긴다. (계정 필요, 사용자가 직접)
- 대안: GitHub Pages / Cloudflare Pages 에 이 폴더를 올린다.
- 올린 뒤 점검: 주소를 폰 브라우저로 열기 → "카메라 시작" → 권한 허용 → 왼손으로 ㄱ·ㅏ·ㅗ. 최초 로딩은 약 22MB(모델 파일 포함)라 와이파이 권장.

## 파일
| 파일 | 역할 |
|---|---|
| index.html / style.css | 화면 (색·간격은 style.css 맨 위 변수만 사용) |
| app.js | 카메라 → MediaPipe 손 좌표 → 분류 → 자막 / 연습 판정 |
| hand.js | 63숫자 정규화 + MLP 계산 (Python과 같은 값, `m2_parity.py`로 검증) |
| model.json | 학습한 모델 (팀 5명 + VARZero, 4450행, 140에포크) |
| ref/ | 참고 사진 24장(Wikimedia Commons, Kwamikagami, CC BY-SA 3.0) + attribution.html. 기본 좌우 반전(왼손 기준), 화면의 '좌우 바꾸기'로 원본 방향 전환(기기에 저장) |
| vendor/ | MediaPipe tasks-vision 1.3.0(Apache-2.0) + hand_landmarker.task — 인터넷 없이 동작 |

## 규칙·설정 (app.js 맨 위 CFG)
- 연습 "맞음": 목표 자모 확률 ≥ 0.7 이 0.3초 이상 유지 (`m3_thresholds.py` 측정: 통과율 87.5%, 오통과율 0.77%)
- 손 검출 신뢰도 0.3, 추적 모드(VIDEO). 학습 데이터를 뽑은 Python 설정(0.3→0.1 재시도, 프레임별 검출)과 맞춘 값.
- 화면은 거울처럼 뒤집어 보여 주지만 **모델에는 뒤집지 않은 원본 프레임**을 넣음 (학습 영상과 같은 방향, 왼손 기준).

## 점검용 URL 옵션 (개발용)
`?src=영상.mov` (카메라 대신 파일) · `&auto=1` · `&cpu=1` · `&conf=0.3` · `&mode=IMAGE` · `&log=1`(프레임별 로그 `window.__dbg.log`)
