from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import gradio as gr
from agent.change_agent import RemoteSensingChangeAgent

def run_agent(before_img, after_img):
    if before_img is None or after_img is None:
        return None, "请上传前后两个时相的遥感影像。", {}

    tmp_dir = Path(tempfile.mkdtemp())
    before_path = tmp_dir / "before.png"
    after_path = tmp_dir / "after.png"
    out_dir = tmp_dir / "result"

    before_img.save(before_path)
    after_img.save(after_path)

    agent = RemoteSensingChangeAgent(config_path=str(ROOT / "configs/default_config.yaml"))
    result = agent.run(str(before_path), str(after_path), str(out_dir))

    overlay_path = result["outputs"]["overlay"]
    report = result["summary"]["report"]

    return overlay_path, report, result["summary"]

demo = gr.Interface(
    fn=run_agent,
    inputs=[
        gr.Image(type="pil", label="前一时相遥感影像 T1"),
        gr.Image(type="pil", label="后一时相遥感影像 T2"),
    ],
    outputs=[
        gr.Image(type="filepath", label="变化区域叠加结果"),
        gr.Textbox(label="自然语言解译报告", lines=16),
        gr.JSON(label="结构化结果 JSON"),
    ],
    title="遥感影像开放词汇变化语义解译 Agent",
    description=(
        "上传双时相遥感影像，系统将检测变化区域，并生成细粒度语义解译报告。"
        "当前版本支持无大模型权重运行，后续可接入 CLIP / VLM / SAM 等模型增强开放词汇能力。"
    ),
)

if __name__ == "__main__":
    demo.launch()
