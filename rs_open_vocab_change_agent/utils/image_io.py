from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def read_image(path: str) -> np.ndarray:
    path = str(path)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def save_image(path: str, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if image.ndim == 2:
        cv2.imwrite(str(path), image)
    else:
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """在 RGB 图像上叠加变化区域。"""
    if mask.max() <= 1:
        mask = (mask * 255).astype("uint8")

    overlay = image.copy().astype("float32")
    red = np.zeros_like(overlay)
    red[..., 0] = 255

    mask_bool = mask > 0
    overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + red[mask_bool] * alpha
    return np.clip(overlay, 0, 255).astype("uint8")

def draw_boxes(image: np.ndarray, regions: list[dict]) -> np.ndarray:
    out = image.copy()
    for i, r in enumerate(regions):
        x, y, w, h = r["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 0), 2)
        cv2.putText(out, str(i + 1), (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return out
