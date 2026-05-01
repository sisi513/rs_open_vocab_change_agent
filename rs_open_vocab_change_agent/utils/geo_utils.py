def estimate_spatial_pattern(regions: list[dict], image_shape: tuple[int, int]) -> str:
    """基于变化斑块的位置和数量，给出简单的空间格局描述。"""
    if not regions:
        return "未检测到显著空间变化格局"

    h, w = image_shape[:2]
    centers = []
    for r in regions:
        x, y, bw, bh = r["bbox"]
        centers.append((x + bw / 2, y + bh / 2))

    avg_x = sum(c[0] for c in centers) / len(centers)
    avg_y = sum(c[1] for c in centers) / len(centers)

    horizontal = "中部"
    vertical = "中部"

    if avg_x < w / 3:
        horizontal = "左侧"
    elif avg_x > 2 * w / 3:
        horizontal = "右侧"

    if avg_y < h / 3:
        vertical = "上部"
    elif avg_y > 2 * h / 3:
        vertical = "下部"

    if len(regions) >= 5:
        density = "多处离散分布"
    elif len(regions) >= 2:
        density = "局部集聚分布"
    else:
        density = "单一区域集中变化"

    return f"变化主要位于影像{vertical}{horizontal}，呈现{density}特征"
