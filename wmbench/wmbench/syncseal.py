"""SyncSeal (Fernandez et al., "Geometric Image Synchronization with Deep Watermarking", ICASSP 2026) as a
blind synchronization step in front of another method's decoder (Exp D add-on, `run_sync_study`).

Uses the released TorchScript model (facebookresearch/wmar, syncseal/paper/syncmodel.jit.pt), which has:
  embed(imgs)                       -> {"imgs_w"}: the input with the synchronization watermark added
  detect(imgs)                      -> {"preds_pts"}: (B, 8) = where the input's corners (TL, TR, BR, BL; x, y)
                                       lie in the original frame, as (p - 128) / 128 on the model's 256 grid
  unwarp(imgs, pts, original_size)  -> the input resized to original_size, then warped into the original frame
                                       (torchvision perspective, zeros outside); corners rounded on the 256 grid
Images here are uint8 HxWx3 RGB like everywhere else in wmbench.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class SyncSeal:
    def __init__(self, path: str | Path, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(path), map_location=self.device).eval()
        self.grid = int(self.model.img_size)

    def _t(self, img: np.ndarray):
        x = self.torch.from_numpy(np.ascontiguousarray(img)).to(self.device)
        return x.permute(2, 0, 1)[None].float() / 255.0

    def _u8(self, x) -> np.ndarray:
        return (x[0].permute(1, 2, 0).clamp(0, 1) * 255).round().to(self.torch.uint8).cpu().numpy()

    def embed(self, img: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            return self._u8(self.model.embed(self._t(img))["imgs_w"])

    def detect(self, img: np.ndarray) -> np.ndarray:
        """(8,) normalized corner positions, see the module docstring."""
        with self.torch.no_grad():
            return self.model.detect(self._t(img))["preds_pts"][0].float().cpu().numpy()

    def unwarp(self, img: np.ndarray, pts: np.ndarray, size: tuple[int, int] = (512, 512)) -> np.ndarray:
        """The released unwarp (what the authors ship)."""
        with self.torch.no_grad():
            p = self.torch.as_tensor(np.asarray(pts, np.float32), device=self.device)[None]
            return self._u8(self.model.unwarp(self._t(img), p, (int(size[0]), int(size[1]))))

    def corners_px(self, pts: np.ndarray, size: tuple[int, int] = (512, 512)) -> np.ndarray:
        """(4, 2) predicted positions of the input's corner pixels in the original frame (pixels of `size`),
        the same mapping as unwarp but without its rounding."""
        c = self.grid / 2.0
        p = np.asarray(pts, np.float64).reshape(4, 2) * c + c
        H, W = size
        return p * np.array([(W - 1) / (self.grid - 1), (H - 1) / (self.grid - 1)])

    def homography(self, pts: np.ndarray, query_hw: tuple[int, int], size: tuple[int, int] = (512, 512)) -> np.ndarray:
        """3x3 map from input pixel coordinates to original-frame pixel coordinates implied by `pts`."""
        hq, wq = query_hw
        src = np.float32([[0, 0], [wq - 1, 0], [wq - 1, hq - 1], [0, hq - 1]])
        return cv2.getPerspectiveTransform(src, np.float32(self.corners_px(pts, size))).astype(np.float64)

    def unwarp_fine(self, img: np.ndarray, pts: np.ndarray, size: tuple[int, int] = (512, 512),
                    fill: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Same prediction, one bilinear warp of the input itself and no rounding: (image, homography)."""
        Hm = self.homography(pts, img.shape[:2], size)
        out = cv2.warpPerspective(img, Hm, (int(size[1]), int(size[0])), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(int(fill),) * 3)
        return out, Hm


def homography_error(Hm: np.ndarray, truth, n: int = 5) -> dict:
    """Like preprocess.registration_error, for a projective estimate: distance (canvas px) between where `Hm`
    and the true affine put an n x n grid over the query's content box."""
    M_true, (x0, y0, x1, y1) = truth
    xs, ys = np.linspace(x0, x1 - 1, n), np.linspace(y0, y1 - 1, n)
    P = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    q = Ph @ Hm.T
    est = q[:, :2] / q[:, 2:3]
    err = np.linalg.norm(est - Ph @ M_true.T, axis=1)
    c = np.array([(x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, 1.0])
    qc = Hm @ c
    return {"err_mean": float(err.mean()), "err_max": float(err.max()),
            "err_center": float(np.linalg.norm(qc[:2] / qc[2] - M_true @ c))}
