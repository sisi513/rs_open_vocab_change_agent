import cv2
import numpy as np

class RegionFeatureExtractor:
    """对变化区域进行区域级特征提取。"""

    def __init__(self, min_area: int = 80):
        self.min_area = min_area

    @staticmethod
    def _dominant_color_name(rgb: np.ndarray) -> str:
        r, g, b = [float(x) for x in rgb]
        if g > r * 1.15 and g > b * 1.15:
            return "green"
        if b > r * 1.10 and b > g * 1.05:
            return "blue"
        if r > 150 and g > 130 and b < 130:
            return "yellow_bare"
        if r > 120 and g > 120 and b > 120:
            return "bright_gray"
        if r < 80 and g < 80 and b < 80:
            return "dark"
        return "mixed"

    def extract(self, before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> list[dict]:
        if mask.max() <= 1:
            mask = (mask * 255).astype("uint8")

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions = []

        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])

            region_mask = labels == i
            before_pixels = before[region_mask]
            after_pixels = after[region_mask]

            before_mean = before_pixels.mean(axis=0) if len(before_pixels) else np.array([0, 0, 0])
            after_mean = after_pixels.mean(axis=0) if len(after_pixels) else np.array([0, 0, 0])
            color_delta = after_mean - before_mean

            before_color = self._dominant_color_name(before_mean)
            after_color = self._dominant_color_name(after_mean)

            aspect_ratio = float(w / max(h, 1))
            compactness = float(area / max(w * h, 1))

            regions.append({
                "id": len(regions) + 1,
                "area": area,
                "bbox": [x, y, w, h],
                "centroid": [float(centroids[i][0]), float(centroids[i][1])],
                "before_mean_rgb": [float(v) for v in before_mean],
                "after_mean_rgb": [float(v) for v in after_mean],
                "color_delta_rgb": [float(v) for v in color_delta],
                "before_color": before_color,
                "after_color": after_color,
                "aspect_ratio": aspect_ratio,
                "compactness": compactness,
            })

        regions.sort(key=lambda r: r["area"], reverse=True)
        return regions
