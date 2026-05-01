from __future__ import annotations
import math

class OpenVocabularyClassifier:
    """
    开放词汇分类接口。
    当前默认使用启发式规则，保证项目开箱即用。
    后续可将 classify_region 替换为 CLIP / RemoteCLIP / VLM 的图文相似度计算。
    """

    def __init__(self, candidate_labels: list[str] | None = None, use_clip: bool = False):
        self.candidate_labels = candidate_labels or [
            "building expansion",
            "new road construction",
            "vegetation decrease",
            "vegetation increase",
            "water body expansion",
            "water body shrinkage",
            "bare land increase",
            "possible disaster damage",
            "urban renewal or reconstruction",
            "farmland change",
        ]
        self.use_clip = use_clip

    def _add(self, scores: dict, label: str, value: float):
        if label in scores:
            scores[label] += value

    def classify_region(self, region: dict) -> dict:
        before_color = region.get("before_color", "mixed")
        after_color = region.get("after_color", "mixed")
        aspect_ratio = region.get("aspect_ratio", 1.0)
        compactness = region.get("compactness", 0.5)
        area = region.get("area", 0)

        scores = {label: 0.05 for label in self.candidate_labels}

        if before_color == "green" and after_color != "green":
            self._add(scores, "vegetation decrease", 0.65)
            self._add(scores, "bare land increase", 0.25)

        if before_color != "green" and after_color == "green":
            self._add(scores, "vegetation increase", 0.70)

        if before_color != "blue" and after_color == "blue":
            self._add(scores, "water body expansion", 0.70)

        if before_color == "blue" and after_color != "blue":
            self._add(scores, "water body shrinkage", 0.70)

        if after_color in {"bright_gray", "mixed"} and before_color in {"green", "yellow_bare", "mixed"}:
            if aspect_ratio > 3.0:
                self._add(scores, "new road construction", 0.65)
            else:
                self._add(scores, "building expansion", 0.55)
                self._add(scores, "urban renewal or reconstruction", 0.30)

        if after_color == "yellow_bare":
            self._add(scores, "bare land increase", 0.60)
            self._add(scores, "farmland change", 0.20)

        if area > 3000 and compactness < 0.45:
            self._add(scores, "possible disaster damage", 0.35)

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        label, raw_score = sorted_scores[0]
        confidence = 1 / (1 + math.exp(-3 * (raw_score - 0.35)))

        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "top_candidates": [
                {"label": k, "score": round(float(v), 4)}
                for k, v in sorted_scores[:5]
            ]
        }

    def classify(self, regions: list[dict]) -> list[dict]:
        enriched = []
        for region in regions:
            pred = self.classify_region(region)
            item = dict(region)
            item["semantic_prediction"] = pred
            enriched.append(item)
        return enriched
