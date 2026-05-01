from pathlib import Path
import sys
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.image_io import save_image

def make_sample_pair(out_dir: str = "data/sample", size: int = 512):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img1 = np.zeros((size, size, 3), dtype=np.uint8)
    img1[:] = [70, 150, 75]

    cv2.rectangle(img1, (40, 340), (210, 480), (190, 170, 100), -1)
    cv2.line(img1, (0, 250), (512, 270), (170, 170, 170), 14)
    cv2.ellipse(img1, (390, 110), (70, 35), 10, 0, 360, (60, 110, 180), -1)

    img2 = img1.copy()

    for x, y, w, h in [(250, 330, 55, 45), (320, 340, 65, 50), (395, 330, 50, 60)]:
        cv2.rectangle(img2, (x, y), (x + w, y + h), (185, 185, 180), -1)
        cv2.rectangle(img2, (x+5, y+5), (x + w-5, y + h-5), (210, 210, 205), 2)

    cv2.line(img2, (230, 400), (500, 470), (180, 180, 175), 18)
    cv2.ellipse(img2, (390, 110), (90, 45), 10, 0, 360, (55, 115, 190), -1)
    cv2.rectangle(img2, (80, 80), (160, 160), (195, 175, 105), -1)

    rng = np.random.default_rng(42)
    noise1 = rng.normal(0, 5, img1.shape).astype(np.int16)
    noise2 = rng.normal(0, 5, img2.shape).astype(np.int16)
    img1 = np.clip(img1.astype(np.int16) + noise1, 0, 255).astype(np.uint8)
    img2 = np.clip(img2.astype(np.int16) + noise2, 0, 255).astype(np.uint8)

    save_image(out_dir / "t1.png", img1)
    save_image(out_dir / "t2.png", img2)
    print(f"示例数据已生成：{out_dir / 't1.png'} 和 {out_dir / 't2.png'}")

if __name__ == "__main__":
    make_sample_pair()
