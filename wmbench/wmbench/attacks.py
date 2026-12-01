"""Classical distortions, intensity sweeps and ordered compositions.

All attacks take and return uint8 HxWx3 RGB arrays. Attacks that change geometry
(resize, crop, rotate) return the transformed image *as is*: detectors receive
it without being rescaled back, so a real crop really misaligns the watermark.

Published code bases use three different operations under the name "crop":
  crop        real crop, smaller output                  (Guidance Watermarking's CenterCrop/RandomCrop)
  crop_mask   zero everything outside the kept region    (Gaussian Shading's random_crop_ratio,
                                                           the 2023 IEEE Access code)
  crop_resize crop then resize back to the original size (Tree-Ring's RandomResizedCrop)
All three are available so results can be compared under each paper's definition.

An attack chain is a list of specs, e.g.
    [{"name": "jpeg", "q": 50}, {"name": "resize", "scale": 0.75}]
and is applied left to right. `chain_name` gives a canonical string used as the
key in result files: "jpeg(q=50)>resize(scale=0.75)".
"""

from __future__ import annotations

import io
import itertools
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from .utils import load_rgb, stable_seed


@dataclass
class AttackContext:
    """Extra data some attacks need: a pool of donor images (never watermarked) and, for fill="cover",
    the folder holding the unwatermarked original of each image (`<cover_dir>/<image_id>.png`)."""

    donor_paths: list = field(default_factory=list)
    cover_dir: str | None = None
    current_id: str | None = None  # set by apply_chain
    _cache: dict = field(default_factory=dict, repr=False)
    _cover: tuple = field(default=(None, None), repr=False)

    def donor(self, rng: np.random.Generator) -> np.ndarray:
        if not self.donor_paths:
            raise RuntimeError("patch/paste attacks need donor images (AttackContext.donor_paths)")
        p = self.donor_paths[int(rng.integers(len(self.donor_paths)))]
        if p not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[p] = load_rgb(p)
        return self._cache[p]

    def cover(self) -> np.ndarray:
        if not self.cover_dir or self.current_id is None:
            raise RuntimeError("fill='cover' needs AttackContext.cover_dir and an image id")
        if self._cover[0] != self.current_id:
            self._cover = (self.current_id, load_rgb(f"{self.cover_dir}/{self.current_id}.png"))
        return self._cover[1]


# ---------------------------------------------------------------------------
# individual distortions
# ---------------------------------------------------------------------------

def identity(img, rng, ctx):
    return img


def jpeg(img, rng, ctx, q: int = 75):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def webp(img, rng, ctx, q: int = 75):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="WEBP", quality=int(q))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def resize(img, rng, ctx, scale: float = 0.5, interp: str = "area"):
    """Rescale by `scale` (output keeps the new size). `area` = cv2.INTER_AREA as in the 2023 code."""
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    flag = {"area": cv2.INTER_AREA, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC,
            "nearest": cv2.INTER_NEAREST}[interp]
    return cv2.resize(img, (nw, nh), interpolation=flag)


def _crop_box(h, w, keep, rng, position):
    side = math.sqrt(keep)
    ch, cw = max(1, round(h * side)), max(1, round(w * side))
    if position == "center":
        top, left = (h - ch) // 2, (w - cw) // 2
    elif position == "corner":
        top, left = 0, 0
    else:
        top = int(rng.integers(0, h - ch + 1))
        left = int(rng.integers(0, w - cw + 1))
    return top, left, ch, cw


def crop(img, rng, ctx, keep: float = 0.5, position: str = "random"):
    """Real crop keeping `keep` of the area (output is smaller)."""
    h, w = img.shape[:2]
    top, left, ch, cw = _crop_box(h, w, keep, rng, position)
    return img[top:top + ch, left:left + cw].copy()


def crop_rect(img, rng, ctx, keep: float = 0.5, aspect: float = 2.0, position: str = "random"):
    """Real crop keeping `keep` of the area with width/height ratio `aspect` relative to the image
    (1.0 = the square-like `crop`; 2.0 = wide strip; 0.5 = tall strip). Output is smaller."""
    h, w = img.shape[:2]
    cw = min(w, max(1, round(w * math.sqrt(keep * aspect))))
    ch = min(h, max(1, round(h * math.sqrt(keep / aspect))))
    if position == "center":
        top, left = (h - ch) // 2, (w - cw) // 2
    elif position == "corner":
        top, left = 0, 0
    else:
        top = int(rng.integers(0, h - ch + 1))
        left = int(rng.integers(0, w - cw + 1))
    return img[top:top + ch, left:left + cw].copy()


def _fill(img, rng, ctx, fill, shape=None) -> np.ndarray:
    """Canvas of `shape` (default: img's) used where content was removed.

    fill: a gray level 0-255, "mean" (mean color of img), "noise" (uniform), "black_noise" (near-black
    with sigma=4 noise), "blur" (img heavily blurred and stretched to the canvas, Instagram-story style),
    "donor" (an unwatermarked photo), "cover" (the unwatermarked original of this image: HiDDeN's Cropout).
    """
    h, w = shape or img.shape[:2]
    if isinstance(fill, (int, float)) and not isinstance(fill, bool):
        return np.full((h, w, 3), int(fill), dtype=np.uint8)
    if fill == "mean":
        return np.broadcast_to(img.reshape(-1, 3).mean(0).round().astype(np.uint8), (h, w, 3)).copy()
    if fill == "noise":
        return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    if fill == "black_noise":
        return np.clip(rng.normal(8, 4, size=(h, w, 3)), 0, 255).round().astype(np.uint8)
    if fill == "blur":
        return cv2.resize(cv2.GaussianBlur(img, (0, 0), sigmaX=16), (w, h), interpolation=cv2.INTER_LINEAR)
    if fill == "donor":
        return cv2.resize(ctx.donor(rng), (w, h), interpolation=cv2.INTER_AREA)
    if fill == "cover":
        c = ctx.cover()
        return c.copy() if c.shape[:2] == (h, w) else cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
    raise ValueError(f"unknown fill {fill!r}")


def crop_mask(img, rng, ctx, keep: float = 0.5, position: str = "random", fill=0):
    """Legacy 'crop': replace everything outside the kept region (black by default), size unchanged.
    The kept pixels stay at their original coordinates (alignment preserved)."""
    h, w = img.shape[:2]
    top, left, ch, cw = _crop_box(h, w, keep, rng, position)
    out = np.zeros_like(img) if fill == 0 else _fill(img, rng, ctx, fill)
    out[top:top + ch, left:left + cw] = img[top:top + ch, left:left + cw]
    return out


def crop_pad(img, rng, ctx, keep: float = 0.5, position: str = "random", anchor: str = "topleft", fill=0):
    """Real crop pasted onto a canvas of the original size: anchor="orig" puts it back at its original
    coordinates (= crop_mask), "topleft"/"center" move it (alignment broken, no rescaling)."""
    h, w = img.shape[:2]
    top, left, ch, cw = _crop_box(h, w, keep, rng, position)
    out = np.zeros_like(img) if fill == 0 else _fill(img, rng, ctx, fill)
    y, x = {"orig": (top, left), "topleft": (0, 0), "center": ((h - ch) // 2, (w - cw) // 2)}[anchor]
    out[y:y + ch, x:x + cw] = img[top:top + ch, left:left + cw]
    return out


def shift(img, rng, ctx, dx: int = 1, dy: int | None = None, mode: str = "fill"):
    """Translate the content by (dx, dy) pixels, same canvas size. mode: "fill" (exposed border black),
    "roll" (circular, no border), "reflect" (mirrored border)."""
    dy = dx if dy is None else dy
    if mode == "roll":
        return np.roll(img, (int(dy), int(dx)), axis=(0, 1))
    h, w = img.shape[:2]
    border = {"fill": cv2.BORDER_CONSTANT, "reflect": cv2.BORDER_REFLECT_101}[mode]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=border, borderValue=(0, 0, 0))


def zoom(img, rng, ctx, z: float = 1.1):
    """Zoom in by `z` about the center (crop the central 1/z of each side, resize back). Equivalent to a
    center crop keeping 1/z^2 of the area seen through a detector that resizes its input."""
    assert z >= 1
    h, w = img.shape[:2]
    ch, cw = max(1, round(h / z)), max(1, round(w / z))
    top, left = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(img[top:top + ch, left:left + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def pad(img, rng, ctx, frac: float = 0.05, fill=255):
    """Add a border of `frac` x height on every side (the output is larger): white/black frames,
    letterboxing, a blurred backdrop or another photo."""
    h, w = img.shape[:2]
    b = max(1, round(frac * h))
    out = _fill(img, rng, ctx, fill, (h + 2 * b, w + 2 * b))
    out[b:b + h, b:b + w] = img
    return out


def trim(img, rng, ctx, px: int = 2, side: str = "left"):
    """Remove `px` pixels from one side ("left", "right", "top", "bottom") or from all four ("all")."""
    h, w = img.shape[:2]
    t, b, l, r = 0, h, 0, w
    if side in ("top", "all"):
        t = px
    if side in ("bottom", "all"):
        b = h - px
    if side in ("left", "all"):
        l = px
    if side in ("right", "all"):
        r = w - px
    return img[t:b, l:r].copy()


def aspect_crop(img, rng, ctx, ratio: float = 0.8):
    """Center crop to aspect ratio width/height = `ratio` (0.8 = 4:5 feed, 1.778 = 16:9, 0.5625 = 9:16)."""
    h, w = img.shape[:2]
    if w / h > ratio:
        cw, ch = max(1, round(h * ratio)), h
    else:
        cw, ch = w, max(1, round(w / ratio))
    top, left = (h - ch) // 2, (w - cw) // 2
    return img[top:top + ch, left:left + cw].copy()


def story(img, rng, ctx, fill=255, ratio: float = 0.5625):
    """Place the image in the middle of a portrait canvas of aspect `ratio` (9:16 story format); the
    bars above and below are `fill` (a color or "blur")."""
    h, w = img.shape[:2]
    H = max(h, round(w / ratio))
    out = _fill(img, rng, ctx, fill, (H, w))
    top = (H - h) // 2
    out[top:top + h] = img
    return out


def screenshot(img, rng, ctx, scale: float = 0.7):
    """A screen capture: the image shown at `scale` inside a same-size canvas with a dark top bar and a
    light background (UI chrome around the content)."""
    h, w = img.shape[:2]
    out = np.full_like(img, 240)
    bar = round(0.06 * h)
    out[:bar] = 40
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    top = min(h - sh, bar + round(0.02 * h))
    left = (w - sw) // 2
    out[top:top + sh, left:left + sw] = small
    return out


def collage(img, rng, ctx, grid: int = 2):
    """The image shrunk into one random cell of a grid x grid collage of unwatermarked photos."""
    h, w = img.shape[:2]
    ch, cw = h // grid, w // grid
    out = np.zeros_like(img)
    cell = int(rng.integers(grid * grid))
    for k in range(grid * grid):
        src = img if k == cell else ctx.donor(rng)
        y, x = (k // grid) * ch, (k % grid) * cw
        out[y:y + ch, x:x + cw] = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_AREA)
    return out


def crop_resize(img, rng, ctx, keep: float = 0.5, position: str = "random"):
    """Crop keeping `keep` of the area, then resize back to the original size.
    This is Tree-Ring's "crop" (torchvision RandomResizedCrop with scale=(keep, keep), ratio=(1, 1))."""
    h, w = img.shape[:2]
    top, left, ch, cw = _crop_box(h, w, keep, rng, position)
    return cv2.resize(img[top:top + ch, left:left + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def patch_insert(img, rng, ctx, area: float = 0.05, source: str = "donor"):
    """Ad insertion: paste a square patch covering `area` of the image at a random spot.

    source="donor" takes the patch from an unwatermarked natural image,
    source="noise" uses uniform noise, source="solid" a random flat color.
    """
    h, w = img.shape[:2]
    side = max(1, round(math.sqrt(area * h * w)))
    side = min(side, h, w)
    top = int(rng.integers(0, h - side + 1))
    left = int(rng.integers(0, w - side + 1))
    if source == "donor":
        d = ctx.donor(rng)
        dh, dw = d.shape[:2]
        if dh < side or dw < side:
            d = cv2.resize(d, (max(dw, side), max(dh, side)))
            dh, dw = d.shape[:2]
        dt = int(rng.integers(0, dh - side + 1))
        dl = int(rng.integers(0, dw - side + 1))
        patch = d[dt:dt + side, dl:dl + side]
    elif source == "noise":
        patch = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    else:
        patch = np.broadcast_to(rng.integers(0, 256, size=3, dtype=np.uint8), (side, side, 3))
    out = img.copy()
    out[top:top + side, left:left + side] = patch
    return out


def paste_into_host(img, rng, ctx, area: float = 0.25):
    """Composite in the other direction: a square crop of `img` (area fraction of the host)
    is pasted into an unwatermarked donor host. Used to measure false attribution
    when a watermarked fragment ends up inside a real image (memes, collages)."""
    host = ctx.donor(rng).copy()
    hh, hw_ = host.shape[:2]
    side = max(1, round(math.sqrt(area * hh * hw_)))
    h, w = img.shape[:2]
    side = min(side, h, w, hh, hw_)
    st = int(rng.integers(0, h - side + 1))
    sl = int(rng.integers(0, w - side + 1))
    top = int(rng.integers(0, hh - side + 1))
    left = int(rng.integers(0, hw_ - side + 1))
    host[top:top + side, left:left + side] = img[st:st + side, sl:sl + side]
    return host


def gaussian_blur(img, rng, ctx, sigma: float = 1.0):
    k = int(2 * math.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma)


def median_blur(img, rng, ctx, k: int = 3):
    return cv2.medianBlur(img, int(k))


def gaussian_noise(img, rng, ctx, sigma: float = 10.0):
    """Additive Gaussian noise, sigma on the 0-255 scale."""
    noisy = img.astype(np.float32) + rng.normal(0, sigma, size=img.shape).astype(np.float32)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def salt_pepper(img, rng, ctx, p: float = 0.05):
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < p / 2] = 0
    out[(m >= p / 2) & (m < p)] = 255
    return out


def brightness(img, rng, ctx, factor: float = 1.5):
    return np.asarray(ImageEnhance.Brightness(Image.fromarray(img)).enhance(factor), dtype=np.uint8)


def brightness_add(img, rng, ctx, delta: float = 0.2):
    """Additive brightness on the [0,1] scale (Guidance Watermarking's 'brightness +0.2')."""
    return np.clip(img.astype(np.float32) + delta * 255, 0, 255).round().astype(np.uint8)


def contrast(img, rng, ctx, factor: float = 1.5):
    return np.asarray(ImageEnhance.Contrast(Image.fromarray(img)).enhance(factor), dtype=np.uint8)


def saturation(img, rng, ctx, factor: float = 1.5):
    return np.asarray(ImageEnhance.Color(Image.fromarray(img)).enhance(factor), dtype=np.uint8)


def rotate(img, rng, ctx, deg: float = 10.0):
    """Rotate around the center, same canvas size, black corners."""
    return np.asarray(Image.fromarray(img).rotate(deg, resample=Image.BILINEAR, expand=False), dtype=np.uint8)


def hflip(img, rng, ctx):
    return img[:, ::-1].copy()


# ---------------------------------------------------------------------------
# faithful copies of attacks from original code bases (used by paper_protocols.py)
# ---------------------------------------------------------------------------

def orig_noise_wrap(img, rng, ctx, std: float = 0.1):
    """Tree-Ring / Gaussian Shading `gaussian_std`: noise*255 is cast to uint8 (negative values wrap
    around to 256+x) and added to the uint8 image with overflow, so the effective result is
    (img + noise) mod 256. Reproduced as is because the papers' numbers were measured this way."""
    noise = (rng.normal(0, std, size=img.shape) * 255).astype(np.int64).astype(np.uint8)
    return (img.astype(np.uint16) + noise).astype(np.uint8)


def orig_pil_blur(img, rng, ctx, radius: float = 4):
    """PIL ImageFilter.GaussianBlur(radius) as in Tree-Ring / Gaussian Shading."""
    from PIL import ImageFilter

    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)


def orig_pil_median(img, rng, ctx, k: int = 7):
    from PIL import ImageFilter

    return np.asarray(Image.fromarray(img).filter(ImageFilter.MedianFilter(k)), dtype=np.uint8)


def orig_color_jitter(img, rng, ctx, brightness: float = 6.0):
    """torchvision ColorJitter(brightness=b): factor ~ U[max(0, 1-b), 1+b]."""
    f = float(rng.uniform(max(0.0, 1 - brightness), 1 + brightness))
    return np.asarray(ImageEnhance.Brightness(Image.fromarray(img)).enhance(f), dtype=np.uint8)


def orig_resized_crop(img, rng, ctx, scale: float = 0.75, ratio: float = 0.75):
    """torchvision RandomResizedCrop(size, scale=(s, s), ratio=(r, r)) as in Tree-Ring:
    crop of area s with aspect ratio w/h = r at a random position, resized back to the input size."""
    h, w = img.shape[:2]
    area = scale * h * w
    cw, ch = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
    cw, ch = min(cw, w), min(ch, h)
    top = int(rng.integers(0, h - ch + 1))
    left = int(rng.integers(0, w - cw + 1))
    return cv2.resize(img[top:top + ch, left:left + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def orig_rotate(img, rng, ctx, deg: float = 75):
    """torchvision RandomRotation((d, d)): nearest interpolation, black fill, same canvas."""
    return np.asarray(Image.fromarray(img).rotate(deg, resample=Image.NEAREST, expand=False), dtype=np.uint8)


def orig_crop_mask_side(img, rng, ctx, ratio: float = 0.6):
    """Gaussian Shading `random_crop_ratio`: keep a random box of side `ratio`, zero the rest."""
    h, w = img.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    out = np.zeros_like(img)
    out[top:top + ch, left:left + cw] = img[top:top + ch, left:left + cw]
    return out


def orig_drop_side(img, rng, ctx, ratio: float = 0.8):
    """Gaussian Shading `random_drop_ratio`: zero a random box of side `ratio`."""
    h, w = img.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    out = img.copy()
    out[top:top + ch, left:left + cw] = 0
    return out


def orig_resize_restore(img, rng, ctx, ratio: float = 0.25):
    """Gaussian Shading `resize_ratio`: torchvision Resize to ratio*size and back (bilinear, antialias)."""
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((int(w * ratio), int(h * ratio)), Image.BILINEAR)
    return np.asarray(small.resize((w, h), Image.BILINEAR), dtype=np.uint8)


def orig_videoseal(img, rng, ctx, op: str = "identity", v: float = 0.0):
    """VideoSeal evaluation transforms (videoseal/augmentation/{geometric,valuemetric}.py) via torchvision:
    rotate(angle, nearest, black fill), resize(side ratio, antialias, output stays small),
    crop(side ratio, random position, output stays small), brightness/contrast(factor),
    gaussian_blur(kernel size, torchvision default sigma), median_filter(kernel size), hflip."""
    import torch
    import torchvision.transforms.functional as TF

    if op == "median_filter":
        return cv2.medianBlur(img, int(v))
    if op == "jpeg":
        return jpeg(img, rng, ctx, q=int(v))
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
    h, w = x.shape[-2:]
    if op == "rotate":
        x = TF.rotate(x, float(v))
    elif op == "resize":
        x = TF.resize(x, [int(v * h), int(v * w)], antialias=True)
    elif op == "crop":
        ch, cw = int(v * h), int(v * w)
        top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        x = x[:, top:top + ch, left:left + cw]
    elif op == "brightness":
        x = TF.adjust_brightness(x, float(v))
    elif op == "contrast":
        x = TF.adjust_contrast(x, float(v))
    elif op == "gaussian_blur":
        x = TF.gaussian_blur(x, int(v))
    elif op == "hflip":
        x = TF.hflip(x)
    elif op != "identity":
        raise ValueError(op)
    return (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def orig_resize_width(img, rng, ctx, ratio: float = 0.5):
    """Resize the width only (HiDDeN/Luo et al. 'Resize Width'), as in the 2023 IEEE Access comparison."""
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * ratio)), h), interpolation=cv2.INTER_LINEAR)


def orig_sp_elementwise(img, rng, ctx, p: float = 0.05):
    """Gaussian Shading `sp_prob`: salt and pepper drawn independently per pixel *and channel*."""
    r = rng.random(img.shape)
    out = np.where(r > 1 - p / 2, 0, img)
    return np.where(r < p / 2, 255, out).astype(np.uint8)


ATTACKS = {
    "identity": identity,
    "jpeg": jpeg,
    "webp": webp,
    "resize": resize,
    "crop": crop,
    "crop_rect": crop_rect,
    "crop_mask": crop_mask,
    "crop_resize": crop_resize,
    "crop_pad": crop_pad,
    "shift": shift,
    "zoom": zoom,
    "pad": pad,
    "trim": trim,
    "aspect_crop": aspect_crop,
    "story": story,
    "screenshot": screenshot,
    "collage": collage,
    "patch_insert": patch_insert,
    "paste_into_host": paste_into_host,
    "gaussian_blur": gaussian_blur,
    "median_blur": median_blur,
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "brightness": brightness,
    "brightness_add": brightness_add,
    "contrast": contrast,
    "saturation": saturation,
    "rotate": rotate,
    "hflip": hflip,
    "orig_noise_wrap": orig_noise_wrap,
    "orig_pil_blur": orig_pil_blur,
    "orig_pil_median": orig_pil_median,
    "orig_color_jitter": orig_color_jitter,
    "orig_resized_crop": orig_resized_crop,
    "orig_rotate": orig_rotate,
    "orig_crop_mask_side": orig_crop_mask_side,
    "orig_drop_side": orig_drop_side,
    "orig_resize_restore": orig_resize_restore,
    "orig_sp_elementwise": orig_sp_elementwise,
    "orig_videoseal": orig_videoseal,
    "orig_resize_width": orig_resize_width,
}


# ---------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------

def spec_name(spec: dict) -> str:
    params = {k: v for k, v in spec.items() if k != "name"}
    if not params:
        return spec["name"]
    inner = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{spec['name']}({inner})"


def chain_name(chain: list[dict]) -> str:
    return ">".join(spec_name(s) for s in chain) if chain else "identity"


def apply_chain(img: np.ndarray, chain: list[dict], image_id: str, ctx: AttackContext | None = None,
                salt: str = "") -> np.ndarray:
    """Apply a chain deterministically: randomness depends on (image, chain, step) only,
    so a watermarked image and its unwatermarked counterpart get the same crop box,
    the same noise and the same donor patch."""
    ctx = ctx or AttackContext()
    ctx.current_id = image_id
    out = img
    cname = chain_name(chain)
    for i, spec in enumerate(chain):
        fn = ATTACKS[spec["name"]]
        rng = np.random.default_rng(stable_seed("attack", salt, image_id, cname, i))
        params = {k: v for k, v in spec.items() if k != "name"}
        out = fn(out, rng, ctx, **params)
        out = np.ascontiguousarray(out, dtype=np.uint8)
    return out


def build_chains(attack_cfg: dict) -> list[list[dict]]:
    """Expand an attack config into a de-duplicated list of chains.

    attack_cfg = {
      "identity": True,
      "singles": {"jpeg": {"q": [90, 50]}, "crop": {"keep": [0.5], "position": ["random"]}},
      "compositions": {"ops": [{"name": "jpeg", "q": 80}, ...], "lengths": [2, 3]},
      "extra": [[{"name": "paste_into_host", "area": 0.25}]],
    }
    In "singles" every list-valued param is swept (cartesian product).
    "compositions" enumerates all ordered arrangements (permutations) of the ops
    for each length, which is what exposes order effects (resize>jpeg vs jpeg>resize).
    """
    chains: list[list[dict]] = []
    if attack_cfg.get("identity", True):
        chains.append([])
    for name, params in (attack_cfg.get("singles") or {}).items():
        keys = list(params)
        values = [v if isinstance(v, list) else [v] for v in params.values()]
        for combo in itertools.product(*values):
            chains.append([{"name": name, **dict(zip(keys, combo))}])
    comp = attack_cfg.get("compositions") or {}
    for L in comp.get("lengths", []):
        for perm in itertools.permutations(comp["ops"], L):
            chains.append([dict(s) for s in perm])
    for ch in attack_cfg.get("extra") or []:
        chains.append([dict(s) for s in ch])
    seen, uniq = set(), []
    for ch in chains:
        n = chain_name(ch)
        if n not in seen:
            seen.add(n)
            uniq.append(ch)
    return uniq


def chain_family(chain: list[dict]) -> str:
    """'identity', the attack name for single attacks, 'composite' for chains of length >= 2."""
    if not chain:
        return "identity"
    if len(chain) == 1:
        return chain[0]["name"]
    return "composite"
