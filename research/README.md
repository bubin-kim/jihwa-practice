# 양손 지화 인식 실험

한글 기본 자모 24개를 인식하는 MediaPipe·MLP의 데이터 개선 기록이다.

- [양손 인식 개선 설계와 라벨 검수 실험 결과](docs/11_양손_자모_인식_개선.md)
- [팀원 촬영·라벨링 안내](docs/12_팀원_양손_촬영과_라벨링.md)
- [빈 라벨링 양식](team_kit/양손_라벨링_양식.csv)
- [세 조건의 실행 로그](m19_log.txt)
- [좌우 처리와 MLP 구조 비교](handedness-experiments.md)

## 실험 재현

Python 3.12와 프로젝트의 [패키지 버전](requirements.txt)을 기준으로 한다. `m19_yt_human_review.py`와 `m15_mlp.py`를 실험 데이터가 있는 로컬 작업 폴더에 두고 아래 명령을 실행한다.

```sh
.venv/bin/python m19_yt_human_review.py --workers 6
```

실행에는 `dataset_bright_orig.csv`, `unified.csv`, `yt_draft/`, `yt_lm/`, `yt_check_82.csv`, `yt_check_82_review_20261209.csv`가 필요하다. 이 입력은 팀의 로컬 작업본에 있다. 좌표 추출기는 `extract_video_h1.py`를 사용한다.

공개 자료는 코드, 설명, 빈 양식, 집계 로그로 구성했다. 팀원 자료와 원본 검수표는 로컬에서 관리한다.
