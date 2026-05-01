from collections import Counter
from agent.prompts import LABEL_ZH
from utils.geo_utils import estimate_spatial_pattern

class SemanticReasoner:
    """
    长链推理模块。
    当前使用结构化规则推理实现，后续可以替换为 LLM 推理。
    """

    def __init__(
        self,
        area_ratio_small: float = 0.01,
        area_ratio_medium: float = 0.05,
        high_confidence_threshold: float = 0.65,
        language: str = "zh",
    ):
        self.area_ratio_small = area_ratio_small
        self.area_ratio_medium = area_ratio_medium
        self.high_confidence_threshold = high_confidence_threshold
        self.language = language

    def summarize(self, regions: list[dict], mask_area: int, image_shape: tuple[int, int]) -> dict:
        h, w = image_shape[:2]
        total_area = h * w
        area_ratio = mask_area / max(total_area, 1)

        if area_ratio < self.area_ratio_small:
            scale_desc = "小范围局部变化"
        elif area_ratio < self.area_ratio_medium:
            scale_desc = "中等规模变化"
        else:
            scale_desc = "大范围显著变化"

        labels = []
        for r in regions:
            pred = r.get("semantic_prediction", {})
            labels.append(pred.get("label", "unknown"))

        label_counter = Counter(labels)
        dominant_label = label_counter.most_common(1)[0][0] if labels else "unknown"
        dominant_zh = LABEL_ZH.get(dominant_label, dominant_label)
        spatial_pattern = estimate_spatial_pattern(regions, image_shape)

        region_sentences = []
        for r in regions[:5]:
            pred = r.get("semantic_prediction", {})
            label = pred.get("label", "unknown")
            label_zh = LABEL_ZH.get(label, label)
            conf = pred.get("confidence", 0.0)
            x, y, bw, bh = r["bbox"]
            region_sentences.append(
                f"区域{r['id']}位于像素框[x={x}, y={y}, w={bw}, h={bh}]，"
                f"面积约{r['area']}像素，主要语义倾向为“{label_zh}”，置信度约{conf:.2f}。"
            )

        if not regions:
            conclusion = "系统未检测到明显变化区域，双时相影像整体变化较弱。"
        else:
            conclusion = (
                f"系统共检测到{len(regions)}个主要变化斑块，变化面积约占整幅影像的"
                f"{area_ratio * 100:.2f}%，属于{scale_desc}。"
                f"{spatial_pattern}。综合区域颜色、形态和空间分布特征判断，"
                f"主导变化类型可能为“{dominant_zh}”。"
            )

        decision_value = self._decision_value(dominant_label)

        report = "\n".join([
            "【遥感影像开放词汇变化语义解译报告】",
            "",
            conclusion,
            "",
            "【区域级解释】",
            "\n".join(region_sentences) if region_sentences else "无显著变化区域。",
            "",
            "【决策辅助说明】",
            decision_value,
        ])

        return {
            "num_regions": len(regions),
            "changed_area_pixels": int(mask_area),
            "changed_area_ratio": round(float(area_ratio), 6),
            "scale_description": scale_desc,
            "dominant_label": dominant_label,
            "dominant_label_zh": dominant_zh,
            "spatial_pattern": spatial_pattern,
            "regions": regions,
            "decision_value": decision_value,
            "report": report,
        }

    @staticmethod
    def _decision_value(label: str) -> str:
        mapping = {
            "building expansion": "该类变化可用于城市建设强度评估、建设用地扩张监测和规划合规性检查。",
            "new road construction": "该类变化可用于交通基础设施更新识别、道路网扩张分析和施工扰动监测。",
            "vegetation decrease": "该类变化可能反映植被退化、建设占用或灾害影响，可服务生态环境监测。",
            "vegetation increase": "该类变化可能反映绿化恢复、农作物生长或生态修复成效。",
            "water body expansion": "该类变化可用于洪涝灾害监测、水域扩张分析和湿地变化评估。",
            "water body shrinkage": "该类变化可用于干旱、水资源变化和湖泊湿地退化监测。",
            "bare land increase": "该类变化可能对应施工裸地、土地清表或耕地扰动，需要结合业务场景进一步核验。",
            "possible disaster damage": "该类变化可能涉及灾害损毁或异常扰动，建议结合灾害事件、气象资料和现场信息进一步确认。",
            "urban renewal or reconstruction": "该类变化可用于城市更新项目跟踪、拆迁重建识别和建设进度评估。",
            "farmland change": "该类变化可用于农业生产监测、耕地保护和土地利用变化分析。",
        }
        return mapping.get(label, "该变化具有一定遥感解译价值，建议结合更高分辨率影像或 GIS 辅助数据进一步分析。")
