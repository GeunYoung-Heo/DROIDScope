# DROIDScope

로봇 시연 데이터 curation을 위한 visual analytics. 서울대학교 정보시각화 및 시각적 분석(2026 Fall) 팀 프로젝트(Team 4)예요.

**웹 탐색기 바로 열기: https://geunyoung-heo.github.io/DROIDScope/**

DROID 1.0.1의 로봇 시연 95,658개를 물체·작업·환경별로 보고, 점수 하나로 시연을 지우는 자동 curation이 (1) 왜 지우는지 알려 주지 않고 (2) 특정 방식·장소의 시연을 통째로 지울 수 있다는 문제를 시각화로 보여 줘요. 이 repo에는 2차(update) 발표용 데모 그림 A·B·C와 웹 탐색기, 그리고 그것을 실제 DROID 데이터로 다시 만드는 코드가 있어요.

| Episode barcode (문제 1) | 접근 방식 bundle | 자동 필터가 지우는 것 (문제 2) |
|---|---|---|
| ![A](figures/demoA_barcode_open_drawer.png) | ![B](figures/demoB_bundle_open_drawer.png) | ![C](figures/demoC_compare_open_drawer.png) |

```
DROIDScope/
├─ README.md                        ← 이 파일
├─ index.html                       ← GitHub Pages 첫 화면 (web/droidscope.html로 이동)
├─ 2차발표_데모후보_구상.md          ← 데모 후보 정리
├─ 2차발표_데모후보_개념스케치.png   ← 가상 데이터 개념도
├─ 2차발표_데모결과_실데이터.md      ← 실제 데이터 결과와 발표 메시지
├─ code/
│  ├─ requirements.txt
│  ├─ download_droid_lowdim.py      ← (선택) Python으로 다운로드
│  ├─ preprocess.py                 ← 원본 parquet → 분석용 파일 (pyarrow 필요)
│  ├─ droid_metrics.py              ← 지표·상태 분할·궤적 정렬·군집 (numpy만 사용)
│  ├─ make_demos.py                 ← 데모 그림 A·B·C
│  └─ make_web_data.py              ← 웹 탐색기용 데이터 (derived/web_data.json)
├─ web/
│  ├─ droidscope.html               ← 웹 탐색기 (브라우저로 바로 열기, 인터넷 없이도 동작)
│  ├─ droidscope_template.html      ← 탐색기 코드 (데이터 자리만 비어 있음)
│  └─ build_web.py                  ← 템플릿 + 데이터 → droidscope.html
├─ derived/                         ← preprocess.py가 만듦 (수십 MB, repo에는 없음)
└─ figures/                         ← make_demos.py가 만듦
```

원본 데이터(약 15 GB)는 repo 바깥(예: `C:\droid\droid_1.0.1`)에 두고, repo에는 코드와 작은 결과물만 올려요. `derived/`와 `figures/summary_*.txt`는 용량이 크거나 원래 장소 이름(주소)이 들어 있어서 `.gitignore`로 뺐어요. 아래 1~4단계를 따라 하면 다시 만들 수 있어요.

---

## 1. 데이터 받기 (영상 제외, 약 15 GB)

```
pip install -U huggingface_hub hf_xet
hf auth login
hf download lerobot/droid_1.0.1 --repo-type dataset --exclude "videos/*" --local-dir C:\droid\droid_1.0.1
```

- `hf auth login`은 권장 사항이에요. huggingface.co → Settings → Access Tokens에서 read 토큰을 만들어 붙여 넣으면 돼요.
- `hf` 명령이 없으면 `huggingface-cli download …`로 같은 옵션을 쓰면 돼요.
- Python으로 받고 싶으면: `python code\download_droid_lowdim.py --dest C:\droid\droid_1.0.1`
- 끊기면 같은 명령을 다시 실행하면 이어서 받아요.
- 정상 기준: `data\chunk-000\` parquet 156개 약 14.4 GB, `meta\` 약 0.7 GB

## 2. 환경 준비

```
pip install -r code\requirements.txt
```

## 3. 전처리 (한 번만, 수 분~십여 분)

```
python code\preprocess.py --droid C:\droid\droid_1.0.1
```

만들어지는 것 (`derived/`)

| 파일 | 내용 |
|---|---|
| `episodes.csv` | 공식 episode 95,658개의 지시문, 성공 여부, 건물, 수집자, 날짜, 길이, 파일 번호와 품질 지표(정지 비율, 잡기 횟수, 경로 효율, jerk 등). 전처리를 다시 돌리면 대기·작업 중 정지 시간도 추가돼요 |
| `frames_drawer.npz` | 지시문에 'drawer'가 들어간 episode의 end-effector 위치·자세, gripper 값, 시간 |
| `orphan_blocks.csv` | data 파일에는 있지만 meta/episodes가 가리키지 않아 제외한 구간 (진단용) |
| `preprocess_info.json` | 사용한 설정, 개수, 임계값 점검용 분위수 |

> **중복 주의:** droid_1.0.1의 data 파일에는 meta/episodes가 가리키지 않는 구간이 약 4.3만 개 섞여 있고, 공식 episode와 같은 episode_index를 써요(실제 확인). 그래서 `preprocess.py`는 meta/episodes의 (파일 번호, index 범위)와 맞는 구간만 공식 episode로 써요.

- 다른 task를 담고 싶으면: `--task-regex "\bcup\b" --task-name cup`
- 처음엔 `--max-files 3`으로 몇 개 파일만 돌려서 잘 되는지 확인해 보세요.

## 4. 데모 그림 만들기

```
python code\make_demos.py
```

전처리를 다시 돌릴 필요는 없어요. `make_demos.py`가 `frames_drawer.npz`에서 상태·지표를 다시 계산해요.

| 그림 | Before → After | 한 줄 메시지 |
|---|---|---|
| `figures/demoA_barcode_open_drawer.png` | 정지 비율 histogram과 상위 10% 삭제선 → 같은 삭제 후보들의 Episode barcode (대기형 / 작업 중 정지형으로 묶음) | 점수는 "지워라"만 말하지만, barcode는 그중 상당수가 앞뒤만 자르면 되는 시연임을 보여준다 (문제 1) |
| `figures/demoB_bundle_open_drawer.png` | 원래 좌표의 3D 궤적 → 잡는 지점에 맞춰 정렬한 접근 경로를 방식별 small multiples로 | 서랍 열기에는 접근 방식이 여러 가지 있다 |
| `figures/demoC_compare_open_drawer.png` | 경로 효율 histogram과 하위 30% 삭제선 → 같은 삭제를 접근 방식·수집 장소별 남는 비율로 | 자동 삭제는 특정 방식·장소를 통째로 지운다 (문제 2) |
| `figures/demoC2_matrix_open_drawer.png` | (예비) 단일 점수 4가지 × 그룹별 남는 비율 | 어떤 점수를 써도 어딘가는 크게 사라진다 |

그림에는 지시문이 'open … drawer'로 시작하고 다른 동작(close, put, pick 등)이 섞이지 않은, 성공한 서랍 열기 episode(2~90초)만 써요. 함께 만들어지는 `derived/open_drawer_metrics.csv`에는 episode별 지표, 접근 방식, 수집 장소, 각 자동 삭제 기준의 유지 여부가 있고, `figures/summary_open_drawer.txt`에는 그림에 들어간 숫자가 모두 있어요.

용어
- **대기:** 시작 위치에서 2 cm 벗어나기 전, 또는 마지막 위치 2 cm 안으로 들어온 뒤의 정지
- **작업 중 정지:** 그 사이(실제로 움직이는 구간)의 정지
- **접근 방식:** 잡은 시연은 잡기 직전 접근 경로로 k-means(k=3), gripper가 한 번도 닫히지 않은 시연은 '안 잡고 열기'
- **접근각:** 잡기 직전 10 cm 동안 내려온 각도 (+는 위에서, −는 아래에서 올라옴)

자주 쓰는 옵션

| 옵션 | 뜻 |
|---|---|
| `--top-frac 0.1` | A: 정지 비율 상위 몇 %를 삭제 후보로 볼지 |
| `--hes-min 1.0` | A: 작업 중 정지가 이 초 이상이면 '작업 중 정지형' |
| `--auto-frac 0.3` | C·C2: 각 점수의 나쁜 쪽에서 지울 비율 |
| `--k 3` | B·C: 잡은 시연의 접근 방식 군집 수 |
| `--min-site 30` | C·C2: 시연이 이 개수 이상인 수집 장소만 표시 |
| `--show-site-names` | 주소처럼 보이는 장소 이름도 그대로 표시 (기본은 '비공개 장소 n'으로 가림, 번호는 전체 데이터 기준이라 웹 탐색기와 같음, 원래 이름은 summary에 기록) |
| `--select-regex`, `--exclude-regex`, `--out-tag` | 다른 task로 그림 만들기 (예: 서랍 닫기) |
| `--include-failures` | 실패 episode도 포함 |
| `--v-idle 0.01`, `--min-idle-s 0.5`, `--close-on 0.3`, `--close-off 0.2` | 정지·gripper 닫힘 판정 임계값 |

## 5. 웹 탐색기 (interactive)

위 GitHub Pages 주소로 열거나, `web/droidscope.html`을 내려받아 브라우저로 열면 돼요 (약 6 MB, 인터넷 없이도 동작). 데이터를 바꿨을 때만 다시 만들면 돼요.

```
python code\make_web_data.py     ← derived/web_data.json (수 초)
python web\build_web.py          ← web/droidscope.html
```

| 영역 | 제안서 task | 할 수 있는 것 |
|---|---|---|
| 탐색 집합 바 | T1 | 지시문 검색, 성공/실패, '발표 데모 집합'(839개), 필터 칩, 초기화 |
| 분포와 빈 칸 | T1 · T2 | 물체·작업·환경 중 두 가지를 행·열로, 나머지는 필터로. 색 = 시연 수 또는 품질 지표(성공률, 정지 비율, 경로 효율, jerk, 길이, 잡기 없는 비율, 자동 필터 삭제율). 점선 칸 = 빈 조합. 칸을 누르면 탐색 집합이 됨 |
| 자동 필터가 지우는 것 | T3 · T5 | 점수·지울 비율·순위 기준·그룹(접근 방식/환경/물체/작업/성공 여부)을 바꿔 가며 그룹별 남는 비율 보기, 남길 episode 번호 복사 |
| 시간 구조와 접근 방식 | T3 · T4 | barcode 정렬(정지 비율, 대기, 작업 중 정지, 길이, 경로 효율, jerk, 잡기 횟수, 접근각)과 묶기, 시간 기준(녹화/움직임 시작), 궤적 옆·위 보기, 군집 수 k. 줄·궤적에 올리면 서로 강조, 누르면 상세 정보 |

- 동사·물체는 지시문에서 규칙으로 뽑았어요 (첫 동사와 그 뒤 명사구의 마지막 명사, place→put 같은 동의어 일부 통합). 제안서의 LLM 추출로 바꾸면 `make_web_data.py`의 `parse_instruction`만 고치면 돼요.
- barcode·궤적은 프레임 데이터가 있는 'drawer' 지시문 4,498개만 볼 수 있어요. 다른 task도 보려면 `preprocess.py --task-regex`로 해당 task의 프레임을 뽑은 뒤 위 두 명령을 다시 실행하세요.
- 접근 방식 군집은 탐색 집합이 바뀔 때마다 그 집합 안에서 다시 계산해요.

## 6. 결과를 볼 때 주의할 점

1. **임계값은 영상으로 확인해야 해요.** 정지(0.01 m/s 미만이 0.5초 이상), 대기(2 cm), gripper 닫힘(0.3/0.2)은 분포를 보고 정한 값이에요. `summary_open_drawer.txt`와 metrics CSV에서 episode 번호를 골라 DROID 영상과 맞춰 보세요.
2. **k=3은 직접 고른 값이에요.** silhouette은 k=2가 가장 높지만(0.28 vs 0.25), k=3에서 '아래에서 올려 잡기'가 따로 드러나요. 군집과 상관없이 접근각만으로 나눠도(10° 미만) 같은 경향이 나와요. 다만 접근 방식 차이 일부는 서랍 높이 같은 장면 차이일 수 있어요.
3. **'안 잡고 열기'가 경로 효율에서 많이 지워지는 건 점수 정의 때문이기도 해요.** 경로 효율은 잡는 지점을 기준점으로 쓰기 때문이에요. 발표에서는 이것을 "점수에 숨은 가정"의 예로 설명하면 돼요.
4. **C·C2는 그 시연들이 좋은 시연이라는 주장이 아니에요.** "점수만 보면 무엇이 사라지는지 안 보인다"는 주장이고, 남길지는 사람이 barcode·궤적·영상을 보고 판단하는 게 DROIDScope의 역할이에요.

## 데이터 출처와 라이선스

- 데이터: [DROID](https://arxiv.org/abs/2403.12945) (Khazatsky et al., RSS 2024), CC BY 4.0. LeRobot 형식의 `lerobot/droid_1.0.1`을 영상 없이 받아 썼어요.
- 그림과 웹 탐색기에 들어 있는 지시문, 품질 지표, 상태 구간, 정렬한 궤적은 DROIDScope 팀이 원본을 가공해 만든 값이에요.
- 수집 장소 이름 중 주소처럼 보이는 15곳은 '비공개 장소 n'으로 바꿔 표시했어요.
