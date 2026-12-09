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
│  ├─ extract_extras.py             ← 원본 parquet → 카메라 자세(전체), 넣기 시연 프레임 (pyarrow 필요)
│  ├─ make_video_clips.py           ← 받아 둔 영상 파일 → 데모용 영상 클립 (imageio-ffmpeg 필요)
│  ├─ make_web_data.py              ← 웹 탐색기용 데이터 (derived/web_data.json)
│  └─ make_embedding.py             ← 시연 지도: 궤적 108차원 → t-SNE·PCA 2차원 + 투영 신뢰도 (scikit-learn 필요)
├─ web/
│  ├─ droidscope.html               ← 웹 탐색기 (브라우저로 바로 열기, 인터넷 없이도 동작)
│  ├─ droidscope_template.html      ← 탐색기 코드 (데이터 자리만 비어 있음)
│  ├─ build_web.py                  ← 템플릿 + 데이터 → droidscope.html
│  └─ videos/                       ← 데모용 영상 클립 (세 카메라를 가로로 붙인 mp4)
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

위 GitHub Pages 주소로 열거나, `web/droidscope.html`을 브라우저(Chrome·Edge 권장)로 열면 돼요 (약 13 MB, 인터넷 없이도 동작). 영상 팝업은 `web/videos/`가 html 옆에 있어야 재생돼요. 데이터를 바꿨을 때만 다시 만들면 돼요.

```
python code\extract_extras.py --droid C:\droid\droid_1.0.1   ← derived/cameras.csv, frames_pickplace.npz (약 10초, 원본 필요)
python code\make_video_clips.py                             ← web/videos/*.mp4, derived/video_clips.json (받아 둔 영상 파일만)
python code\make_web_data.py                                ← derived/web_data.json (약 1분)
python code\make_embedding.py                               ← derived/embedding.json (시연 지도, 약 1~2분)
python web\build_web.py                                     ← web/droidscope.html (embedding.json이 있으면 함께 넣음)
```

화면은 발표의 선별 단계(찾기 → 거르기 → 확인하기 → 내보내기) 순서이고, 위에 고정된 바에서 단계로 바로 이동할 수 있어요.

| 단계 | 제안서 task | 할 수 있는 것 |
|---|---|---|
| 탐색 집합 바 | T1 | 지시문 검색, 성공/실패, '발표 데모 집합'(839개), 조건 칩, 적용한 필터 칩(주황), 필터 켜기/끄기, 초기화. 탐색 집합 수 → 필터 후 남는 수 |
| STEP 1 찾기 · 분포와 빈 칸 | T1 · T2 | 물체·작업·환경 중 두 가지를 행·열로, 나머지는 필터로. 색 = 시연 수 또는 품질 지표. 점선 칸 = 빈 조합. 칸을 누르면 탐색 집합이 됨. **필터를 적용하면 '필터 후' 분포로 바뀌고, 필터 때문에 통째로 사라진 칸은 주황 점선**, 행·열 합계는 전/후를 겹쳐 그림. 색 '필터 후 남는 비율' |
| STEP 2 거르기 ① · 품질 필터와 잃는 것 | T3 · T5 | 규칙 하나 미리보기(점수·지울 비율·순위 기준·그룹별 남는 비율) ↔ 적용한 필터 조합 보기. **조건 조합 필터**: 미리본 규칙 추가, 프리셋 고르기, 직접 만들기(지표·크다/작다·값), 규칙별 삭제 수, 조합 후 남는 수 |
| STEP 3 거르기 ② · 카메라 시점 지도 | T2 · T5 | 로봇을 위에서 본 지도에 전체 episode의 외부 카메라 위치·방향. 지도를 눌러 목표 카메라를 놓고(끌어서 위치·방향 조정) 거리·각도·높이 기준으로 비슷한 시점만 남기기, 기준을 좁힐수록 남는 수 곡선, '가장 흔한 시점에 놓기' |
| STEP 4 확인하기 ① · 시연 지도 | T3 · T4 · T5 | 궤적 종류마다 시연을 점 하나로 놓은 지도. 잡는 지점에 맞춘 접근 24점 + 잡은 뒤 12점의 x·y·z(**108차원**)를 **t-SNE**(가까운 이웃·군집·이상 시연용)와 **PCA**(전체 거리·퍼짐용)로 2차원에 놓고, 둘 사이를 바꾸면 점이 움직이며 이어져요. 색: 접근 방식 군집 / 2단계 미리보기 규칙으로 지워질 시연 / 적용한 필터로 지워진 시연(**지워지는 비율이 특히 높은 영역을 점선으로 표시**) / 점별 투영 왜곡(Missing·False neighbor, CheckViz 방식). **드래그 올가미 = 탐색 집합**(모든 view에 반영). **점을 누르면 원래 108차원에서 가장 비슷한 시연 10개**(경로 점 사이 평균 차이 cm, 지도 순위, 필터 상태)와 지도에 그 이웃을 선으로 표시 → 상세·영상으로 넘겨 보기, 11개로 탐색 집합 만들기, 모두 내보내기에서 빼기. 지도 신뢰도 표: Trustworthiness·Continuity(k = 10), 거리 순위 상관 ρ |
| STEP 4 확인하기 ② · 시간 구조와 궤적 | T3 · T4 | barcode(정렬·묶기·시간 기준 녹화/움직임/잡기 시작)와 접근 방식 궤적. 궤적 좌표계: **잡는 지점 기준**(시연마다 잡는 위치를 원점, 당기는/옮기는 방향을 맞춤 → 접근 방식 비교) ↔ **로봇 기준**(로봇 base 좌표 → 작업 공간 커버리지, 잡는 위치가 집합 중앙에서 Q3 + 1.5·IQR 넘게 떨어진 '특이 위치'는 주황; barcode 정렬·묶기 '작업 위치 특이도'로 찾기). 궤적 종류: 서랍 4,498개, **넣기 16,489개**(잡는 지점 원점, 옮기는 방향 오른쪽). ▶ 표시 = 영상 있음. 행 두께(자동/4~20px, 두꺼우면 barcode만 스크롤). **줄·궤적을 누르면 상세 팝업**: 첫 줄 전체에 세 카메라 영상, 영상과 동기화된 barcode·궤적, 지표, 이전/다음(← → 키), **'이 데이터 제거'**(내보낼 목록에서 빼기, 다시 누르면 되돌림), '이 카메라를 시점 목표로' |
| STEP 5 내보내기 | T5 | 최종 집합의 episode 번호를 쉼표 목록 / JSON(조건·필터·직접 제거 목록 포함) / Python 리스트로 복사·파일 저장. 팝업에서 직접 뺀 시연 목록(번호를 누르면 상세, ×로 다시 넣기) |
| 두 집합 비교 (A/B) | T5 | 집합 1·2 저장(필터 후 또는 필터 전), 구성 비교(환경·작업·물체), 지표 중앙값, 한쪽에만 있는 시연 확인·상세 보기 |

- 동사·물체는 지시문에서 규칙으로 뽑았어요 (첫 동사와 그 뒤 명사구의 마지막 명사, place→put 같은 동의어 일부 통합). 제안서의 LLM 추출로 바꾸면 `make_web_data.py`의 `parse_instruction`만 고치면 돼요.
- barcode·궤적은 프레임 데이터가 있는 '서랍'(지시문에 drawer) 4,498개와 '넣기'(첫 지시문이 put/place … in, pick … put … in) 16,489개만 볼 수 있어요. 궤적 종류는 탐색 집합에 많은 쪽으로 자동으로 골라요.
- 조건 조합 필터의 규칙은 추가할 때의 기준값으로 고정돼요 (예: '경로 효율 하위 30%' → 그때의 경계값 0.46 이하 삭제). 그래서 행렬의 다른 칸에도 같은 기준이 적용돼요. 점수가 없는 시연은 지우지 않아요.
- 카메라 자세는 `camera_extrinsics.exterior_1_left/2_left`(로봇 base 기준, 외부 회전 xyz)이고 광축은 카메라 +z예요. 실제 데이터로 확인했어요 (광축과 작업 공간 방향의 각 중앙값 18°).
- 영상은 데모용으로 일부만 받았어요 (외부 카메라 file-029·031·052·053, 손목 카메라 file-018·031·032). 같은 파일에 든 서랍·넣기 성공 시연만 클립이 있어요. 다른 시연도 보려면 해당 파일을 받은 뒤 `make_video_clips.py`를 다시 실행하세요.
- 접근 방식 군집은 탐색 집합이 바뀔 때마다 그 집합 안에서 다시 계산해요 (2,500개가 넘으면 표본으로 중심을 구함).
- 시연 지도(`make_embedding.py`): 좌표가 모두 같은 단위(m)라 차원별 표준화는 하지 않았어요 (하면 거의 안 움직이는 축이 과장돼요). t-SNE는 scikit-learn, perplexity 30, PCA 초기화, seed 0이고, PCA 지도에 회전·뒤집기만 맞췄어요. 신뢰도는 Trustworthiness·Continuity (Venna & Kaski 2001, sklearn `trustworthiness`와 같은 값으로 검증)와 표본 2,000개의 거리 순위 상관이에요. 실제 값 (k = 10):

  | 궤적 종류 | 지도 | Trustworthiness | Continuity | 거리 순위 상관 ρ |
  |---|---|---|---|---|
  | 서랍 4,441개 | t-SNE | 0.975 | 0.954 | 0.549 |
  | 서랍 4,441개 | PCA | 0.825 | 0.960 | 0.773 |
  | 넣기 16,237개 | t-SNE | 0.992 | 0.971 | 0.651 |
  | 넣기 16,237개 | PCA | 0.870 | 0.983 | 0.835 |

  t-SNE는 가까운 이웃을, PCA는 전체 거리를 더 잘 지켜요 (강의 L8의 local / global 구분). 그래서 t-SNE 지도에서는 군집·이상 시연만 읽고 군집 사이 거리·크기·밀도는 읽지 않아요 (Jeon et al., "Stop Misusing t-SNE and UMAP for Visual Analytics", IEEE VIS 2026). 잡는(접촉) 지점이 없어 경로를 맞출 수 없는 시연(서랍 57개, 넣기 252개)은 지도에서 빠져요.
- '비슷한 시연'은 지도 좌표가 아니라 원래 108차원 거리로 브라우저에서 바로 찾아요. 지도 순위가 기준(max(5k, 0.5%)위) 밖인 이웃은 Missing, 지도에서만 가까운 시연은 False로 표시해요.

## 6. 결과를 볼 때 주의할 점

1. **임계값은 영상으로 확인해야 해요.** 정지(0.01 m/s 미만이 0.5초 이상), 대기(2 cm), gripper 닫힘(0.3/0.2)은 분포를 보고 정한 값이에요. `summary_open_drawer.txt`와 metrics CSV에서 episode 번호를 골라 DROID 영상과 맞춰 보세요.
2. **k=3은 직접 고른 값이에요.** silhouette은 k=2가 가장 높지만(0.28 vs 0.25), k=3에서 '아래에서 올려 잡기'가 따로 드러나요. 군집과 상관없이 접근각만으로 나눠도(10° 미만) 같은 경향이 나와요. 다만 접근 방식 차이 일부는 서랍 높이 같은 장면 차이일 수 있어요.
3. **'안 잡고 열기'가 경로 효율에서 많이 지워지는 건 점수 정의 때문이기도 해요.** 경로 효율은 잡는 지점을 기준점으로 쓰기 때문이에요. 발표에서는 이것을 "점수에 숨은 가정"의 예로 설명하면 돼요.
4. **C·C2는 그 시연들이 좋은 시연이라는 주장이 아니에요.** "점수만 보면 무엇이 사라지는지 안 보인다"는 주장이고, 남길지는 사람이 barcode·궤적·영상을 보고 판단하는 게 DROIDScope의 역할이에요.

## 데이터 출처와 라이선스

- 데이터: [DROID](https://arxiv.org/abs/2403.12945) (Khazatsky et al., RSS 2024), CC BY 4.0. LeRobot 형식의 `lerobot/droid_1.0.1`을 영상 없이 받아 썼어요.
- 그림과 웹 탐색기에 들어 있는 지시문, 품질 지표, 상태 구간, 정렬한 궤적은 DROIDScope 팀이 원본을 가공해 만든 값이에요.
- 수집 장소 이름 중 주소처럼 보이는 15곳은 '비공개 장소 n'으로 바꿔 표시했어요.
