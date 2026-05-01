from pathlib import Path
import json
import yaml

from utils.image_io import read_image, save_image, overlay_mask, draw_boxes
from utils.logger import get_logger
from models.change_detector import ChangeDetector
from models.feature_extractor import RegionFeatureExtractor
from models.open_vocab_classifier import OpenVocabularyClassifier
from agent.reasoning import SemanticReasoner
from agent.prompts import DEFAULT_OPEN_VOCABULARY_LABELS

class RemoteSensingChangeAgent:
    """遥感影像开放词汇变化语义解译 Agent 总控类。"""

    def __init__(self, config_path: str = "configs/default_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.logger = get_logger()

        cd_cfg = self.config.get("change_detection", {})
        sem_cfg = self.config.get("semantic_reasoning", {})

        self.detector = ChangeDetector(
            diff_method=cd_cfg.get("diff_method", "lab"),
            threshold_mode=cd_cfg.get("threshold_mode", "otsu"),
            min_area=cd_cfg.get("min_area", 80),
            morph_kernel_size=cd_cfg.get("morph_kernel_size", 5),
            morph_iterations=cd_cfg.get("morph_iterations", 2),
        )

        self.extractor = RegionFeatureExtractor(min_area=cd_cfg.get("min_area", 80))

        labels = sem_cfg.get("candidate_labels", DEFAULT_OPEN_VOCABULARY_LABELS)
        self.open_vocab_classifier = OpenVocabularyClassifier(candidate_labels=labels)

        self.reasoner = SemanticReasoner(
            area_ratio_small=sem_cfg.get("area_ratio_small", 0.01),
            area_ratio_medium=sem_cfg.get("area_ratio_medium", 0.05),
            high_confidence_threshold=sem_cfg.get("high_confidence_threshold", 0.65),
            language=self.config.get("output", {}).get("language", "zh"),
        )

    @staticmethod
    def _load_config(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def run(self, before_path: str, after_path: str, output_dir: str = "outputs/demo_result") -> dict:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("读取双时相遥感影像")
        before = read_image(before_path)
        after = read_image(after_path)

        if before.shape[:2] != after.shape[:2]:
            self.logger.info("检测到两期影像尺寸不同，自动将前一时相影像 resize 到后一时相尺寸")
            import cv2
            before = cv2.resize(before, (after.shape[1], after.shape[0]))

        self.logger.info("执行变化检测")
        det_result = self.detector.detect(before, after)
        mask = det_result["mask"]
        mask_area = int((mask > 0).sum())

        self.logger.info("提取变化斑块区域特征")
        regions = self.extractor.extract(before, after, mask)

        self.logger.info("执行开放词汇变化语义分类")
        regions = self.open_vocab_classifier.classify(regions)

        self.logger.info("执行语义推理并生成自然语言报告")
        summary = self.reasoner.summarize(regions, mask_area, after.shape)

        overlay = overlay_mask(after, mask)
        overlay_with_boxes = draw_boxes(overlay, regions)

        save_image(output_dir / "change_mask.png", mask)
        save_image(output_dir / "overlay.png", overlay_with_boxes)

        result = {
            "input": {
                "before": str(before_path),
                "after": str(after_path),
            },
            "outputs": {
                "change_mask": str(output_dir / "change_mask.png"),
                "overlay": str(output_dir / "overlay.png"),
                "report": str(output_dir / "report.txt"),
                "json": str(output_dir / "result.json"),
            },
            "summary": summary,
        }

        with open(output_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        with open(output_dir / "report.txt", "w", encoding="utf-8") as f:
            f.write(summary["report"])

        self.logger.info(f"完成，结果已保存到：{output_dir}")
        return result
