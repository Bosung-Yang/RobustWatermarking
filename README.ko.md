# RobustWatermarking: 이미지 워터마크의 crop 강건성은 어떻게 재는가

[English](README.md)

이미지 워터마크를 crop으로 평가하는 방식을 다룬 연구의 벤치마크 코드와 공개 결과입니다. 같은 "crop 50%"라도
기존 연구들은 두 가지 서로 다른 방식으로 잽니다.

- **마스크형(masked crop)**: 남긴 영역은 제자리에 두고 나머지를 채워(검정, 회색, 흰색, 원본 등) 원래 크기 그대로
  탐지기에 넣습니다. 탐지기는 원래 좌표의 이미지를 받습니다.
- **절단형(cut crop)**: 잘라 낸 이미지를 그대로 넣습니다. 탐지기가 입력을 리사이즈하면서 워터마크가 원래 자리에서
  밀리고 배율이 바뀝니다.

이 벤치마크는 crop을 탐지기 입력에서 본 네 요소, 곧 **이동 T, 배율 Z, 남은 영역 C, 채움 F**로 나눕니다. 요소를 하나씩
바꾸거나 실제 프레이밍(화면비 crop, 스토리, 스크린샷, 콜라주 등)을 흉내 낸 최대 149개 편집 체인으로 워터마킹 방법
11개를 평가합니다. 탐지기 앞단의 처리(정해진 자리에 패딩, 테두리 자동 자르기, 원본과의 특징점 정합, SyncSeal을 이용한
원본 없는 동기화)가 점수를 얼마나 바꾸는지도 잽니다.

## 구성

```
wmbench/                  벤치마크 패키지
  wmbench/                편집 체인(attacks.py), methods/, 파이프라인, 임계값, crop 분석,
                          탐지기 앞단 처리(preprocess.py), SyncSeal 래퍼, GRN 탐침
  configs/default.yaml    데이터 크기, 방법별 설정, 공격 그리드(full, lite, crop_study, crop_study_lite)
  run_local.py            GPU 한 장용 명령줄 실행기
  notebooks/              Colab 노트북(notebooks/build_notebook.py가 생성, 안내는 한국어)
  gcp/                    Google Cloud spot GPU VM용 스크립트
  tests/                  단위 테스트와 CPU 스모크 테스트
data/                     공개 결과(이미지별 CSV와 요약), data/README.md 참고
analysis/                 data/로 그림과 표를 다시 만드는 스크립트
```

## 평가한 방법

| 코드 이름 | 방법 | 종류 | 비트 | 구현 |
|---|---|---|---|---|
| `dwtdct` | DWT-DCT | 변환 영역, 사후 | 48 | `invisible-watermark` 패키지 |
| `hidden` | HiDDeN | 사후 CNN | 48 | TorchScript 변환본(VideoSeal 저자들이 48비트로 다시 학습한 모델) |
| `mbrs` | MBRS | 사후 CNN | 256 | TorchScript 변환본 |
| `cin` | CIN | 사후 INN | 30 | TorchScript 변환본 |
| `trustmark` | TrustMark (Q) | 사후 | 100 | TorchScript 변환본 |
| `wam` | Watermark Anything | 사후, 영역 탐지 | 32 | TorchScript 변환본 |
| `videoseal` | VideoSeal v1.0 | 사후 | 256 | 공식 코드와 체크포인트 |
| `pixelseal` | PixelSeal | 사후 | 256 | 공식 코드와 체크포인트 |
| `treering` | Tree-Ring | 생성 중 삽입 | zero-bit | Stable Diffusion 2.1 base 위 재구현 |
| `gaussian_shading` | Gaussian Shading | 생성 중 삽입 | 256 | Stable Diffusion 2.1 base 위 재구현 |
| `guidance_vs` | VideoSeal 디코더를 쓰는 Guidance 워터마킹 | 생성 중 삽입 | 256 | 원 논문의 빠른 설정으로 재구현 |

TorchScript 변환본은 VideoSeal 문서가 안내하는 것(Hugging Face `tangtianzhong/img-wm-torchscript`, 고정 리비전)이며,
강도 설정도 같습니다. 사후 방법은 COCO val2017 500장(512 x 512 중앙 crop)으로, 생성 중 삽입 방법은
Stable-Diffusion-Prompts의 프롬프트 300개로 평가합니다. 프롬프트마다 같은 시드로 워터마크 이미지와 워터마크 없는
이미지를 한 쌍씩 만듭니다.

## 설치

```bash
git clone https://github.com/Bosung-Yang/RobustWatermarking.git
cd RobustWatermarking
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Python 3.12와 PyTorch 2.14(CUDA 12.6)로, Windows 10의 6 GB GPU(RTX 2060)와 L4 GPU를 단 Linux Google Cloud VM에서
시험했습니다. `analysis/`의 분석 스크립트는 CPU만 있으면 됩니다.

## 공개 데이터로 그림과 표 다시 만들기 (CPU, 몇 분)

저장소 최상위 폴더에서 실행합니다. 스크립트는 `data/`만 읽고 결과는 `outputs/`(git에 올리지 않음)에 씁니다.

```bash
python analysis/generate_figures.py           # outputs/figures/: 요소별 곡선, 넣는 방식 그림(개요 그림은 아래 참고)
python analysis/make_appendix_assets.py       # outputs/tables/*.tex(감사, 체인, 모양, 방향, 계열) + 채움 heatmap
python analysis/recompute_table5_gt.py        # 탐지 규칙 score > thr로 다시 계산한 넣는 방식 표
python analysis/summarize_registration.py --check   # 정합 요약; --check는 기본 요약을 먼저 재현해 확인
python analysis/summarize_sync.py             # SyncSeal 요약
```

결과는 `data/`에 공개한 요약과 정확히 같습니다. 개요 그림은 워터마크 이미지 한 장
(`work/runs/exp1/wm/pixelseal/000000000285.png`)의 썸네일을 쓰는데, 이 파일은 벤치마크를 돌린 뒤에만
생깁니다(`run_local.py data`, `run_local.py posthoc pixelseal`). 파일이 없으면 `generate_figures.py`는 이 그림만
건너뜁니다.

## 벤치마크 실행 (GPU)

모든 명령은 `wmbench/` 폴더에서 실행합니다. 결과와 캐시는 작업 폴더에 저장됩니다. 작업 폴더는 `--root`로 정하고,
없으면 환경 변수 `WMBENCH_ROOT`, 그것도 없으면 `<저장소>/work`입니다.

```
<root>/runs/<exp>/    data/(커버, donor, 프롬프트)  wm/ neg/ meta/  results*/  analysis*/
<root>/cache/         Hugging Face·torch 캐시, TorchScript 기준선, COCO, SyncSeal 모델
<root>/videoseal/     facebookresearch/videoseal 클론(자동 생성)
```

모든 단계는 행을 바로바로 저장하고 끝난 (이미지, 체인) 쌍은 건너뜁니다. 언제든 멈췄다가 같은 명령으로 이어서 할 수
있습니다. 처음에는 `--limit 50`으로 빠르게 확인하세요.

**1. 데이터 (실행 폴더마다 한 번).** COCO val2017(약 800 MB)을 받아 커버 500장과 donor 200장(워터마크를 넣지 않는
이미지로, 패치 삽입·붙여 넣기·콜라주에 씀)을 만들고, 프롬프트 300개를 저장합니다.

```bash
python run_local.py data
python run_local.py --exp crop300 data         # 생성 중 삽입 방법용 실행 폴더
```

**2. 사후 방법.** 워터마크를 넣고, 워터마크 이미지와 깨끗한 원본에 같은 편집 체인을 적용한 뒤 탐지합니다.

```bash
python run_local.py posthoc all                                                    # 1단계 그리드(프리셋 "full")
python run_local.py posthoc all --preset crop_study --results-subdir results_crop  # crop 연구의 149개 체인
python run_local.py negpool all --n 4000      # 낮은 FPR 임계값용 깨끗한 COCO 이미지(results_negpool/)
```

**3. 생성 중 삽입 방법.** 워터마크/무워터마크 쌍을 생성하고 같은 체인을 돌립니다. Tree-Ring과 Gaussian Shading은
탐지할 때마다 DDIM inversion이 필요해 느립니다. 공개한 결과는 L4에서 수십 GPU 시간이 걸렸습니다(`wmbench/gcp/` 참고).

```bash
python run_local.py --exp crop300 gen guidance_vs --limit 300 --preset crop_study --results-subdir results_crop
python run_local.py --exp crop300 gen treering --limit 300 --preset crop_study --results-subdir results_crop --neg-identity-only
python run_local.py --exp crop300 gen gaussian_shading --limit 300 --preset crop_study --results-subdir results_crop --neg-identity-only
python run_local.py calibrate guidance_vs --n 8           # guidance 강도(wm_scale) 탐색
python run_local.py repro --set wm_scale=500              # 원 논문의 G-VS 대 VS 비교 재현
```

**4. crop 연구 분석.** 깨끗한 음성 이미지로 FPR 1%·0.1% 임계값을 정하고, 체인별 TPR과 비트 정확도(부트스트랩 구간
포함), 요소별 곡선, TPR 50% 허용치, 순위 상관을 계산합니다.

```bash
python run_local.py crop-analyze                 # -> runs/exp1/analysis_crop/
python run_local.py --exp crop300 crop-analyze   # -> runs/crop300/analysis_crop/
```

**5. 탐지기 앞단 처리(넣는 방식)** (사후 방법 8개, 체인 25개, 워터마크 150장 + 깨끗한 이미지 150장; DWT-DCT는
60 + 60)와 그 밖의 추가 실험입니다.

```bash
python run_local.py preprocess all        # resize / pad_tl / pad_center / autotrim / oracle 재정렬
python run_local.py preprocess-reg all    # + 워터마크 없는 원본과의 SIFT/RANSAC 정합
python run_local.py preprocess-sync all   # + SyncSeal을 이용한 원본 없는 동기화(모델 파일은 아래 참고)
python run_local.py shape all             # 같은 면적을 1:2, 2:1 띠로 자른 crop
python run_local.py probe                 # PixelSeal, VideoSeal, WAM의 GRN·공간 logit 탐침
python run_local.py paper-check all       # 각 방법을 원 논문의 평가 방식으로 다시 실행
python run_local.py analyze               # 1단계 표와 그래프 -> runs/exp1/analysis/
python run_local.py progress              # 지금까지 저장된 행 수
```

**외부 자원.** 처음 쓸 때 자동으로 받습니다: COCO val2017, VideoSeal 저장소와 체크포인트, TorchScript 기준선,
Stable Diffusion 2.1 base(`sd2-community/stable-diffusion-2-1-base`, 원래 가중치의 미러), 프롬프트
(`Gustavosta/Stable-Diffusion-Prompts`). SyncSeal 모델만 직접 받아야 합니다. facebookresearch/wmar의
`syncmodel.jit.pt`를 `<root>/cache/syncseal/syncmodel.jit.pt`에 두세요. 이 파일들은 이 저장소에 다시 배포하지
않으며, 각자의 라이선스를 따릅니다.

### Colab과 Google Cloud

- `wmbench/notebooks/`: 방법마다 Colab 노트북 하나와 데이터·분석 노트북입니다. `wmbench/` 폴더를 Drive의
  `MyDrive/wmbench/`에 올려 씁니다. 노트북을 직접 고치지 말고 `notebooks/build_notebook.py`를 고친 뒤 다시 만드세요.
- `wmbench/gcp/`: 오래 걸리는 탐지를 spot GPU VM에서 돌립니다. 예산 상한, 선점 뒤 자동 재시작, 버킷 동기화가
  들어 있습니다. `wmbench/gcp/README.md`를 참고하세요.

## 테스트

```bash
cd wmbench
python tests/test_local.py                    # CPU 스모크 테스트: 편집 체인, DWT-DCT, 파이프라인 전체
python -m pytest tests/test_crop_extensions.py   # crop 연구 보조 함수(pip install pytest)
```

`tests/test_local.py --videoseal <repo>`와 `--tiny-sd`를 주면 VideoSeal 계열과 생성 중 삽입 코드 경로도 시험합니다.

## 공개 데이터

| 폴더 | 내용 |
|---|---|
| `data/joint_benchmark/` | 11개 방법의 149개 체인 벤치마크: 체인별 TPR과 비트 정확도, 임계값, 요소별 곡선, 허용치, 순위 상관과 그 점검 |
| `data/exp_d_preprocess/` | 넣는 방식: 처리별 이미지 단위 결과, 정합·SyncSeal 기록, 보정한 요약 |
| `data/shape_crop/` | 같은 면적의 띠 crop, 한 축 이동, 순환 이동 |
| `data/exp_i_convnext_probe/` | PixelSeal, VideoSeal, WAM의 GRN 탐침 |
| `data/baseline_and_repro/` | 1단계 왜곡 실험, 화질, 원 논문 수치와의 대조 |
| `data/literature_audit/` | 워터마킹 논문 26편의 crop 평가 방식 |

파일별 설명은 [data/README.md](data/README.md)(영어)에 있습니다.

## 라이선스

코드와 공개 결과 표는 MIT 라이선스입니다(`LICENSE`). 코드가 내려받는 데이터셋과 모델 가중치(COCO, Stable Diffusion,
VideoSeal, TorchScript 기준선, SyncSeal)는 이 저장소에 포함되지 않으며 각자의 라이선스를 따릅니다.

## 인용

관련 논문이 출판되면 인용 정보를 추가합니다.
