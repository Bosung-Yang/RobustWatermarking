"""Builds one Colab notebook per method (+ data and analysis notebooks).

    python notebooks/build_notebook.py

Edit the cells here, not in the generated .ipynb files. All notebooks share the same setup
cells, so paths and installs never drift between them.
"""

import json
from pathlib import Path

OUT = Path(__file__).parent

POSTHOC = {
    "videoseal": "VideoSeal v1.0 (256 bits)",
    "pixelseal": "PixelSeal (256 bits)",
    "trustmark": "TrustMark-Q (100 bits)",
    "wam": "Watermark Anything (32 bits)",
    "hidden": "HiDDeN (48 bits)",
    "mbrs": "MBRS (256 bits)",
    "cin": "CIN (30 bits)",
    "dwtdct": "DWT-DCT (48 bits, CPU 런타임으로 충분)",
}
GENERATIVE = {
    "treering": "Tree-Ring (zero-bit, 탐지에 DDIM inversion)",
    "gaussian_shading": "Gaussian Shading (256 bits, 탐지에 DDIM inversion)",
    "guidance_vs": "Guidance Watermarking G-VS (256 bits, 재구현: 보정 + 재현 확인)",
}


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(keepends=True)})

    def save(self, name, gpu=True):
        meta = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}}
        if gpu:
            meta["accelerator"] = "GPU"
        nb = {"cells": self.cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}
        (OUT / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", name)


SAVE_NOTE = """
**저장 방식:** 결과는 Drive에 바로 쓰입니다(행 수 또는 60초마다, 생성·보정은 이미지 1장마다, `fsync`).
세션이 끊기면 **0번 셀부터 다시 실행 → 같은 실행 셀을 다시 실행**하면 끝난 부분은 건너뛰고 이어서 합니다.
"""


def setup_cells(nb: NB, diffusers: bool = False, run_root: str = 'exp1', need: str = 'data/covers',
                need_msg: str = '00_setup_data.ipynb 를 먼저 실행하세요'):
    nb.md("## 0. 설정 (매 세션 실행)")
    nb.code(r"""
from google.colab import drive
drive.mount('/content/drive')

CODE_DIR = '/content/drive/MyDrive/wmbench'            # 업로드한 프로젝트 폴더
RUN_ROOT = '/content/drive/MyDrive/wmbench_runs/RUNNAME'  # 이미지·메타·결과""".replace('RUNNAME', run_root) + r"""
CACHE    = '/content/drive/MyDrive/wmbench_cache'      # 작은 체크포인트 캐시 (세션 간 유지)
HF_LOCAL = '/content/hf_cache'                         # 대용량 HF 모델은 VM 로컬 디스크에 (Drive에 쓰면 깨질 수 있음)
VIDEOSEAL_REPO = '/content/videoseal'
""")
    pip = 'invisible-watermark omegaconf einops "timm==0.9.16" lpips pytorch_msssim safetensors PyWavelets scikit-image datasets av pycocotools'
    extra = ""
    if diffusers:
        extra = ("\n!pip install -q -U diffusers transformers accelerate"
                 "\n# Colab 기본 torchao(구버전)는 최신 diffusers와 충돌 (FqnToConfig ImportError). wmbench는 쓰지 않음"
                 "\n!pip uninstall -y -q torchao")
    nb.code(f"""
%%capture
!pip install -q {pip}{extra}
!test -d /content/videoseal || git clone -q --depth 1 https://github.com/facebookresearch/videoseal /content/videoseal
""")
    nb.code(r"""
import os, sys, gc
assert os.path.exists(f'{CODE_DIR}/wmbench/__init__.py'), (
    f'{CODE_DIR}/wmbench/__init__.py 가 없습니다. Drive에 올린 폴더 구조를 확인하세요 '
    f'(MyDrive/wmbench/wmbench/*.py). 현재 {CODE_DIR}: {os.listdir(CODE_DIR) if os.path.exists(CODE_DIR) else "없음"}')
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
from wmbench.utils import setup_cache_dirs
setup_cache_dirs(HF_LOCAL)         # import diffusers 전에 호출

import torch
from wmbench.config import load_config, chains_for, method_kwargs
from wmbench import data, pipeline, analysis, calibrate
from wmbench.methods import build_method

cfg = load_config(f'{CODE_DIR}/configs/default.yaml')
PATHS = {
    'videoseal_repo': VIDEOSEAL_REPO,
    'videoseal_cache': f'{CACHE}/videoseal',
    'baseline_dir': f'{CACHE}/wm_torchscript',
}

def free(m=None):
    del m
    gc.collect(); torch.cuda.empty_cache()

def progress(name):
    # 지금까지 Drive에 저장된 진행 상황
    meta = pipeline.read_jsonl(f'{RUN_ROOT}/meta/{name}.jsonl')
    res = f'{RUN_ROOT}/results/{name}.csv'
    n_res = sum(1 for _ in open(res)) - 1 if os.path.exists(res) else 0
    print(f'{name}: 삽입/생성 {len(meta)}장, 공격+탐지 {max(n_res, 0)}행 저장됨')

assert os.path.exists(f'{RUN_ROOT}/NEED'), 'NEEDMSG'
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
""".replace('NEEDMSG', need_msg).replace('NEED', need))


def quick_summary_cell(nb: NB, names: list[str]):
    nb.md("## 이 방법의 결과 요약")
    nb.code(f"""
NAMES = {names!r}
df = analysis.load_results(RUN_ROOT, NAMES)
display(analysis.quality_table(RUN_ROOT, NAMES))
summ = analysis.summary(df, fpr=0.01)
display(summ.pivot_table(index='attack', columns='method', values=['bit_acc', 'tpr@0.01']).round(3))
""")


# ---------------------------------------------------------------------------
# 00: data
# ---------------------------------------------------------------------------
nb = NB()
nb.md("""
# 00. 설정 확인 + 데이터 준비 (한 번만, CPU 런타임 가능)

모든 노트북이 같은 `RUN_ROOT`를 씁니다. 이 노트북을 먼저 한 번 실행하세요.

- COCO val2017(약 800 MB)을 VM 로컬에 받아서, 고른 이미지만 512×512 PNG로 Drive에 저장합니다(커버 500장, donor 200장).
- 생성형 방법용 프롬프트를 저장합니다(Stable-Diffusion-Prompts에서 300개).
""")
nb.code(r"""
from google.colab import drive
drive.mount('/content/drive')
CODE_DIR = '/content/drive/MyDrive/wmbench'
RUN_ROOT = '/content/drive/MyDrive/wmbench_runs/exp1'
""")
nb.code("""
%%capture
!pip install -q datasets scikit-image
""")
nb.code(r"""
import os, sys
assert os.path.exists(f'{CODE_DIR}/wmbench/__init__.py'), f'코드 폴더 확인: {CODE_DIR}'
sys.path.insert(0, CODE_DIR)
from wmbench.config import load_config
from wmbench import data
cfg = load_config(f'{CODE_DIR}/configs/default.yaml')
data.prepare_covers(RUN_ROOT, cfg['data']['n_covers'], cfg['data']['n_donors'], cfg['data']['size'])
data.prepare_prompts(RUN_ROOT, cfg['data']['n_prompts'])
""")
nb.save("00_setup_data.ipynb", gpu=False)


# ---------------------------------------------------------------------------
# post-hoc: one notebook per method
# ---------------------------------------------------------------------------
for key, title in POSTHOC.items():
    names = [key]
    nb = NB()
    nb.md(f"""
# post-hoc: {title}

1. 삽입: 커버 이미지에 워터마크 → `wm/{names[0]}/`, `meta/{names[0]}.jsonl`
2. 공격+탐지: 워터마크 이미지와 원본(커버)에 같은 공격 → `results/{names[0]}.csv`

T4 기준 500장 × full 그리드(77개 조건 × 워터마크/원본)는 30~60분이며 대부분 CPU 공격 연산입니다.
처음엔 `LIMIT = 50`으로 확인한 뒤 `None`으로 늘리세요.
{SAVE_NOTE}""")
    setup_cells(nb, diffusers=False)
    nb.md("## 1. 실행")
    nb.code(f"""
NAMES = {names!r}
LIMIT = 50          # None = 커버 전체
PRESET = 'full'     # 'full' | 'lite'
chains = chains_for(cfg, PRESET)
for n in NAMES: progress(n)
""")
    nb.code("""
for name in NAMES:
    m = build_method(name, PATHS, **method_kwargs(cfg, name))
    pipeline.embed_posthoc(m, RUN_ROOT, limit=LIMIT)
    pipeline.attack_detect(m, RUN_ROOT, chains, limit=LIMIT)
    free(m)
    progress(name)
""")
    quick_summary_cell(nb, names)
    nb.save(f"posthoc_{key}.ipynb", gpu=(key != "dwtdct"))


# ---------------------------------------------------------------------------
# generative: one notebook per method
# ---------------------------------------------------------------------------
for key, title in GENERATIVE.items():
    nb = NB()
    nb.md(f"""
# 생성형: {title}

SD 2.1-base(`sd2-community` 미러)는 세션마다 VM 로컬에 받습니다(1~2분). **GPU 런타임(T4) 필수.**

1. (Guidance) 보정: 논문의 운용점에 맞는 하이퍼파라미터 찾기 → `calibration/{key}.csv`
2. 생성: 프롬프트마다 워터마크 이미지 + 같은 시드의 무워터마크 이미지 → `wm/`, `neg/`, `meta/`
3. 공격+탐지 → `results/{key}.csv`
{SAVE_NOTE}""")
    setup_cells(nb, diffusers=True)

    if key == "guidance_vs":
        nb.md("""
## 1. 보정
논문(SD2, G-VS): PSNR 약 18.5 dB. 이 재구현(빠른 버전)은 같은 `wm_scale`에서 이미지를 덜 바꾸므로 값을 올려 가며 맞춥니다.
""")
        nb.code(r"""
CAL_N = 8
cal_prompts = [p['prompt'] for p in data.load_prompts(f'{RUN_ROOT}/data/prompts.jsonl')[:CAL_N]]
for s in [250, 500, 1000]:
    calibrate.calibrate('guidance_vs', cal_prompts, RUN_ROOT, PATHS, method_kwargs(cfg, 'guidance_vs'), wm_scale=s)
    display(calibrate.calibration_table(RUN_ROOT, 'guidance_vs'))
""")
        nb.md("""
## 1b. 논문 핵심 주장 재현
같은 프롬프트·시드의 무워터마크 이미지에 post-hoc VideoSeal을 넣은 것(VS)과 guidance로 생성한 것(G-VS)을
논문 공격 세트(JPEG 50/80, brightness +0.2, contrast ×2, center crop 50%)로 비교합니다. 논문은 공격 평균에서 G-VS > VS 입니다.
""")
        nb.code(r"""
BEST = dict(wm_scale=500)   # 보정 결과에서 고른 값
display(calibrate.reproduce_guidance_claim(cal_prompts, RUN_ROOT, PATHS, method_kwargs(cfg, 'guidance_vs'), **BEST))
""")
    else:
        nb.code("BEST = {}   # 공식 코드와 같은 기본 설정")

    nb.md(f"""
## 2. 생성 → 공격+탐지
{"Tree-Ring·Gaussian Shading 탐지는 이미지·조건마다 DDIM inversion(50 step)이 필요해 느립니다(T4에서 수 초). `lite` 그리드와 100~200장을 권장합니다." if key in ("treering", "gaussian_shading") else "탐지는 빠르므로 장수를 늘려도 됩니다. 생성 시간이 대부분입니다."}
""")
    nb.code(f"""
GEN_LIMIT = 100
PRESET = {'"lite"' if key in ("treering", "gaussian_shading") else '"full"'}
progress('{key}')
""")
    nb.code(f"""
m = build_method('{key}', PATHS, **{{**method_kwargs(cfg, '{key}'), **BEST}})
pipeline.generate(m, RUN_ROOT, limit=GEN_LIMIT)
progress('{key}')
""")
    nb.code(f"""
pipeline.attack_detect(m, RUN_ROOT, chains_for(cfg, PRESET), limit=GEN_LIMIT)
free(m)
progress('{key}')
""")
    quick_summary_cell(nb, [key])
    nb.save(f"gen_{key}.ipynb", gpu=True)


# ---------------------------------------------------------------------------
# crop study: in-generation methods at 300 prompts (Colab)
# ---------------------------------------------------------------------------
nb = NB()
nb.md(r"""
# Crop study: 생성형 3종 300장 (Colab)

로컬 실행(`<root>/runs/exp1`)은 100장을 돌리고, 여기서는 **300장**을 새 실행 폴더 `wmbench_runs/crop300`에 만듭니다.
프롬프트·시드가 같아서 앞 100장은 로컬과 같은 이미지가 나와야 합니다(교차 검증용).

**준비 (한 번):** 아래 두 폴더를 Drive에 그대로 올립니다.
- `wmbench/` → `MyDrive/wmbench/` (예전 폴더는 지우고 교체, `wmbench (1)` 같은 사본이 생기지 않게)
- `wmbench_runs/crop300/` → `MyDrive/wmbench_runs/crop300/` (프롬프트 300개, donor 200장)

**런타임:** A100 권장(Tree-Ring·Gaussian Shading 탐지마다 DDIM inversion). L4도 가능, T4는 느림.
방법마다 셀이 나뉘어 있고, 끊기면 0번 셀부터 다시 실행 후 같은 셀을 다시 돌리면 이어서 합니다.
예상(A100): Tree-Ring·GS 각 1~1.5시간, Guidance 1~2시간.
""" + SAVE_NOTE)
setup_cells(nb, diffusers=True, run_root='crop300', need='data/prompts.jsonl',
            need_msg='MyDrive/wmbench_runs/crop300/data/prompts.jsonl 이 없습니다. colab_upload 폴더를 올렸는지 확인하세요')
nb.md("## 1. 공통 설정")
nb.code(r"""
GEN_LIMIT = 300
RESULTS = f'{RUN_ROOT}/results_crop'
PRESET = {'treering': 'crop_study_lite', 'gaussian_shading': 'crop_study_lite',
          'guidance_vs': 'crop_study'}
NEG_ONLY_IDENTITY = {'treering', 'gaussian_shading'}   # inversion이 비싸서 음성은 identity만

def run(name):
    m = build_method(name, PATHS, **method_kwargs(cfg, name))
    pipeline.generate(m, RUN_ROOT, limit=GEN_LIMIT)
    pipeline.attack_detect(m, RUN_ROOT, chains_for(cfg, PRESET[name]), limit=GEN_LIMIT, results_dir=RESULTS,
                           neg_chains={'identity'} if name in NEG_ONLY_IDENTITY else None)
    free(m)
    n = sum(1 for _ in open(f'{RESULTS}/{name}.csv')) - 1
    print(f'{name}: meta {len(pipeline.read_jsonl(f"{RUN_ROOT}/meta/{name}.jsonl"))}장, results_crop {n}행')
""")
for key in ["treering", "gaussian_shading", "guidance_vs"]:
    nb.md(f"## 2. {GENERATIVE[key]}")
    nb.code(f"run('{key}')")
nb.md(r"""## 3. 결과 내려받기
`results_crop/`과 `meta/`만 압축합니다(이미지는 제외). 로컬 실행 폴더 `<root>/runs/crop300/`에 풀면 됩니다.""")
nb.code(r"""
!cd "{RUN_ROOT}" && zip -qr /content/crop300_results.zip results_crop meta
from google.colab import files
files.download('/content/crop300_results.zip')
""")
nb.save("crop300_generative.ipynb", gpu=True)


# ---------------------------------------------------------------------------
# 99: analysis across methods
# ---------------------------------------------------------------------------
nb = NB()
nb.md("""
# 99. 전체 분석 (CPU 런타임 가능)
`results/`에 있는 모든 방법을 함께 봅니다. 결과를 로컬로 옮기려면 마지막 셀로 `results/`와 `meta/`만 압축하세요.
""")
nb.code(r"""
from google.colab import drive
drive.mount('/content/drive')
CODE_DIR = '/content/drive/MyDrive/wmbench'
RUN_ROOT = '/content/drive/MyDrive/wmbench_runs/exp1'
import sys; sys.path.insert(0, CODE_DIR)
import matplotlib.pyplot as plt
from wmbench import analysis
df = analysis.load_results(RUN_ROOT)
methods = sorted(df.method.unique())
print(df.method.value_counts())
display(analysis.quality_table(RUN_ROOT, methods))
summ = analysis.summary(df, fpr=0.01)
display(summ.pivot_table(index='attack', columns='method', values='bit_acc').round(3))
""")
nb.code(r"""
for fam, param in [('jpeg', 'q'), ('resize', 'scale'), ('crop', 'keep'), ('crop_mask', 'keep'),
                   ('patch_insert', 'area'), ('gaussian_noise', 'sigma')]:
    curve = analysis.intensity_curve(summ, fam, param)
    if len(curve):
        curve.plot(marker='o', title=f'{fam}: bit accuracy vs {param}', figsize=(6, 3.5)); plt.show()
""")
nb.code(r"""
# 순서 효과: A>B 와 B>A 의 bit accuracy 차이 (2023 논문의 resize>JPEG vs JPEG>resize)
display(analysis.order_effects(summ).head(30))
# 거짓 귀속: 워터마크 조각을 실제 이미지에 붙였을 때 '워터마크 있음' 판정 비율
display(summ[summ.family == 'paste_into_host'][['method', 'attack', 'tpr@0.01', 'neg_pos_rate@0.01']])
""")
nb.code(r"""
# 비트별 robustness 히트맵 (2023 논문 Fig. 6/10), 메시지가 있는 모든 방법
for name in methods:
    attacks = [a for a in summ[summ.method == name].attack if a.count('>') <= 1][:25]
    mat = analysis.per_bit_accuracy(df, name, attacks)
    if len(mat):
        analysis.plot_per_bit(mat, title=name); plt.show()
""")
nb.code(r"""
# 로컬로 가져갈 결과만 압축 (이미지 제외)
!cd "{RUN_ROOT}" && zip -qr /content/drive/MyDrive/wmbench_results.zip results meta calibration 2>/dev/null; ls -lh /content/drive/MyDrive/wmbench_results.zip
""")
nb.save("99_analysis.ipynb", gpu=False)

old = OUT / "wmbench_colab.ipynb"
if old.exists():
    old.unlink()
    print("removed old wmbench_colab.ipynb")
