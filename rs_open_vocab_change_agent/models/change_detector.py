import cv2
import numpy as np
from skimage.filters import threshold_otsu

class ChangeDetector:
    """
    基础变化检测模块。
    当前实现采用传统视觉差异方法，后续可以替换为 ChangeFormer、BIT、Siamese-UNet 等深度模型。
    """

    def __init__(
        self,
        diff_method: str = "lab",
        threshold_mode: str = "otsu",
        min_area: int = 80,
        morph_kernel_size: int = 5,
        morph_iterations: int = 2,
    ):
        self.diff_method = diff_method
        self.threshold_mode = threshold_mode
        self.min_area = min_area
        self.morph_kernel_size = morph_kernel_size
        self.morph_iterations = morph_iterations

    def _compute_difference(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        before = cv2.resize(before, (after.shape[1], after.shape[0]))

        if self.diff_method == "gray":
            b = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
            a = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(b, a)
        else:
            b_lab = cv2.cvtColor(before, cv2.COLOR_RGB2LAB)
            a_lab = cv2.cvtColor(after, cv2.COLOR_RGB2LAB)
            diff = cv2.absdiff(b_lab, a_lab)
            diff = np.linalg.norm(diff.astype("float32"), axis=2)
            diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        return diff

    def _threshold(self, diff: np.ndarray) -> np.ndarray:
        if self.threshold_mode == "otsu":
            try:
                th = threshold_otsu(diff)
            except Exception:
                th = float(diff.mean() + diff.std())
        else:
            th = float(diff.mean() + diff.std())

        mask = (diff > th).astype("uint8") * 255
        return mask

    def _postprocess(self, mask: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_kernel_size, self.morph_kernel_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=self.morph_iterations)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean = np.zeros_like(mask)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_area:
                clean[labels == i] = 255

        return clean

    def detect(self, before: np.ndarray, after: np.ndarray) -> dict:
        diff = self._compute_difference(before, after)
        raw_mask = self._threshold(diff)
        mask = self._postprocess(raw_mask)

        return {
            "diff_map": diff,
            "raw_mask": raw_mask,
            "mask": mask,
        }
