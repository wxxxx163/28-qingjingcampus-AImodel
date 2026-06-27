# 青净校园 — 生活垃圾智能分类与投放辅助系统

基于深度学习的端到端垃圾智能分类推理管线，面向校园等场景的垃圾投放辅助。

## 研究思路

垃圾分类的难点在于：**同一材质在不同污染状态下可能属于不同类别**。例如一个干净的塑料瓶是可回收物，但沾了油污的塑料餐盒就属于其他垃圾。传统单阶段分类模型（图像 → 四大类）是一个黑箱，既难以解释"为什么这样分"，也难以针对性地修正某一类错误。

本项目的思路是 **"检测 → 属性识别 → 规则映射"三级解耦**：

```
输入图像
  │
  ▼
[YOLOv11]  目标检测  →  N 个垃圾目标边界框
  │
  ▼
[ROI 裁剪] 每个框 → 独立 ROI
  │
  ▼
[MobileNetV3]  多任务属性识别  →  (材质, 污染状态) × N
  │
  ▼
[规则引擎]  (材质, 污染) → 四大类  × N
  │
  ▼
输出：可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾
```

### 为什么这样做

1. **可解释性**：最终结果可以回溯到"检测到了什么材质 + 污染程度如何"，不是黑箱输出
2. **灵活性**：规则引擎的映射表可替换。不同城市（如上海 vs 北京）的垃圾分类细则不同，只需修改规则表而无需重新训练模型
3. **可维护性**：检测、属性识别、规则三个模块独立——YOLO 漏检了就去优化检测，材质识别不准就去优化 MobileNetV3，分类规则不对就改规则表，互不干扰
4. **部署友好**：MobileNetV3-Small 参数量约 1.6M，支持 ONNX Runtime 推理，适合边缘设备部署

## 模型理解

### YOLOv11 目标检测器 (`models/detection.py`)

- 基于 Ultralytics YOLOv11-nano，做**单类检测**（只检测"垃圾目标"）
- 支持 PyTorch 和 ONNX 两种推理后端，通过配置切换
- 输出：每个目标的边界框 (x1,y1,x2,y2) 和置信度

### MobileNetV3 属性识别网络 (`models/attribute_net.py`)

- **共享 Backbone**：MobileNetV3-Small，提取 576 维特征向量
- **双分类头**（多任务学习）：
  - Material Head：8 分类（纸/塑料/金属/玻璃/织物/厨余/有害品/其他）
  - Contamination Head：4 分类（干净/油污/有残渣/有害状态）
- 两个任务共享底层特征表示，参数量仅约 1.6M
- ImageNet 预训练 + Dropout 正则化

### 规则引擎 (`engine/rule_engine.py`)

核心映射逻辑：

| 材质 | 干净 | 油污/残渣 | 有害状态 |
|------|------|----------|----------|
| 纸/塑料/金属/玻璃/织物 | 🔵 可回收 | ⚫ 其他 | ⚫ 其他 |
| 厨余 | 🟢 厨余 | 🟢 厨余 | 🟢 厨余 |
| 有害品 | 🔴 有害 | 🔴 有害 | 🔴 有害 |
| 其他 | ⚫ 其他 | ⚫ 其他 | ⚫ 其他 |

- 规则表完整覆盖 8×4=32 种组合
- 支持自定义规则注入（适配不同地方法规）
- 初始化时自动校验规则完整性

## 项目结构

```
garbage_classifier/
├── config.py              # 模型配置、类别枚举、超参数
├── models/
│   ├── detection.py       # YOLOv11 检测器封装
│   ├── attribute_net.py   # MobileNetV3 多任务属性网络 + 推理封装
│   └── pipeline.py        # 三级管线串联（检测→属性→规则）
├── engine/
│   ├── rule_engine.py     # 规则引擎（材质+污染→四大类）
│   └── label_mapping.py   # 中英文标签、颜色、投放指引
├── utils/
│   ├── image_utils.py     # 图像加载、缩放、ROI裁剪、预处理
│   └── visualization.py   # 检测框与分类标签的可视化绘制
└── tests/
    └── test_pipeline.py   # 单元测试（配置/规则/网络/管线/可视化）
```

## 快速开始

```python
from garbage_classifier import GarbageClassificationPipeline
from garbage_classifier.utils.image_utils import load_image

# 初始化管线
pipeline = GarbageClassificationPipeline()

# 推理
image = load_image("test.jpg")          # → RGB (H,W,3)
results = pipeline(image)

# 查看结果
for r in results:
    print(f"{r.category_name} | 材质={r.material_name}({r.material_conf:.0%}) "
          f"| 污染={r.contamination_name}({r.contamination_conf:.0%})")
    print(f"  → {r.disposal_tip}")

# 可视化
annotated = pipeline.visualize(image, results)
```

## 配置说明

`ModelConfig` 中关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `yolo_model_name` | `yolo11n` | YOLO 模型（nano 版适合边缘设备） |
| `yolo_conf_threshold` | 0.25 | 检测置信度阈值 |
| `mobilenet_version` | `small` | 属性网络规模 (small/large) |
| `attr_input_size` | 224 | 属性网络输入尺寸 |
| `device` | `cpu` | 推理设备 (cpu/cuda) |
| `use_onnx` | `False` | 是否启用 ONNX Runtime 推理 |
