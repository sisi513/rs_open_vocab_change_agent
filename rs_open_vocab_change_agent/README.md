# 面向遥感影像的开放词汇变化语义解译 Agent

本项目是一个面向 **双时相遥感影像变化解译** 的可运行原型系统，目标不是只输出传统变化检测中的二值 Mask，而是进一步生成 **开放词汇、细粒度、人类可读的自然语言变化描述**，用于灾害监测、城市扩张分析、土地利用变化识别、规划辅助等场景。

项目采用“可落地运行 + 可继续升级”的设计方式：

- 在没有大模型权重的情况下，系统可以使用传统图像差异、形态学处理、连通域分析和规则推理生成变化描述；
- 在具备 CLIP、遥感视觉语言模型或自定义 VLM 权重时，可以替换 `models/open_vocab_classifier.py` 中的分类模块，实现更强的开放词汇识别；
- 系统结构按 Agent 思路组织，方便后续接入多模态大模型、LLM 推理链、GIS 空间知识库等模块。

## 1. 项目亮点

1. **双时相变化检测**
   - 输入前后两期遥感影像；
   - 输出变化区域 Mask、变化区域可视化叠加图、变化目标框。

2. **开放词汇变化语义解译**
   - 不局限于固定类别；
   - 可通过文本候选标签描述变化类型，例如：建筑扩张、道路新增、植被减少、水体扩张、裸地增加、灾害损毁等。

3. **长链推理 Agent 流程**
   - Step 1：读取双时相遥感影像；
   - Step 2：进行影像预处理与配准假设检查；
   - Step 3：提取多尺度差异特征；
   - Step 4：生成变化区域 Mask；
   - Step 5：对变化斑块进行区域级特征分析；
   - Step 6：结合开放词汇标签和地理空间常识生成自然语言描述；
   - Step 7：输出结构化 JSON、可视化结果和文本报告。

## 2. 项目结构

```text
rs_open_vocab_change_agent/
├── agent/
│   ├── change_agent.py
│   ├── reasoning.py
│   └── prompts.py
├── models/
│   ├── change_detector.py
│   ├── feature_extractor.py
│   └── open_vocab_classifier.py
├── utils/
│   ├── image_io.py
│   ├── geo_utils.py
│   └── logger.py
├── web/
│   └── app.py
├── scripts/
│   ├── run_demo.py
│   └── make_sample_data.py
├── configs/
│   └── default_config.yaml
├── data/sample/
├── outputs/
└── requirements.txt
```

## 3. 安装环境

建议 Python 版本：`3.9+`

```bash
pip install -r requirements.txt
```

## 4. 快速运行

### 4.1 生成示例数据

```bash
python scripts/make_sample_data.py
```

### 4.2 命令行运行 Agent

```bash
python scripts/run_demo.py --before data/sample/t1.png --after data/sample/t2.png --output outputs/demo_result
```

### 4.3 启动 Web 演示

```bash
python web/app.py
```

## 5. 输出文件

运行后会生成：

```text
outputs/demo_result/
├── change_mask.png
├── overlay.png
├── report.txt
└── result.json
```

## 6. 如何接入真正的 CLIP / VLM

当前 `models/open_vocab_classifier.py` 提供了一个可运行的启发式开放词汇分类器，同时预留了 CLIP 接口。

后续可改造为：

```python
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
```

然后将变化区域裁剪图与候选文本标签同时编码，计算图文相似度，实现真正的开放词汇识别。

如果使用遥感领域模型，可以替换为：

- RS-CLIP
- RemoteCLIP
- GeoChat
- Qwen-VL
- InternVL
- GroundingDINO + SAM
- Segment Anything Model 2

## 7. 项目申报可用表述

本系统面向遥感影像变化检测中“只能输出掩码、缺少语义解释”的问题，构建了一个开放词汇变化语义解译 Agent。系统接收双时相遥感影像后，首先通过视觉差异建模获得变化区域，再对变化斑块进行多尺度特征分析，并结合开放词汇标签和地理空间常识进行多步推理，最终生成细粒度自然语言变化描述。相比传统变化检测方法，该系统不仅能定位变化区域，还能解释“发生了什么变化、变化可能意味着什么、对城市规划或灾害监测有什么影响”，从而降低遥感数据人工解译成本，提高变化监测结果的可读性和决策价值。
