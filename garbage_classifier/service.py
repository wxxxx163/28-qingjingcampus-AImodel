"""
青净校园 — AI 推理服务

FastAPI 服务，实现 AI推理服务对接说明 v1.0 中模型端接口:
  - POST /api/infer  主推理
  - GET  /health     健康检查
  - GET  /           上传页面

启动:
    uvicorn garbage_classifier.service:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
from io import BytesIO
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from garbage_classifier.config import ModelConfig
from garbage_classifier.models.pipeline import GarbageClassificationPipeline
from garbage_classifier.engine.label_mapping import CATEGORY_CN
from garbage_classifier.utils.visualization import encode_image_to_base64

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ai_service")

# ============================================================
# 初始化
# ============================================================

app = FastAPI(
    title="青净校园 AI 推理",
    description="YOLO + ConvNeXt 层级分类推理管线",
    version="1.0.0",
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

MODEL_VERSION = "yolo26m-convnext-v1.0.0"

# 延迟初始化管线（首次请求时加载）
_pipeline: Optional[GarbageClassificationPipeline] = None


def get_pipeline() -> GarbageClassificationPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("加载模型管线...")
        config = ModelConfig()  # 自动检测 GPU/CPU
        _pipeline = GarbageClassificationPipeline(config)
        _pipeline._ensure_initialized()
        logger.info("模型管线就绪")
    return _pipeline


# ============================================================
# 首页 — 上传页面
# ============================================================

@app.get("/")
async def index():
    html_path = os.path.join(STATIC_DIR, "upload.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ============================================================
# 健康检查
# ============================================================

def _detect_gpu() -> bool:
    """检测当前环境是否有可用的 CUDA GPU"""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "modelVersion": MODEL_VERSION,
        "gpuAvailable": _detect_gpu(),
    }


# ============================================================
# 主推理接口
# ============================================================

@app.post("/api/infer")
async def infer(file: UploadFile = File(...)):
    """
    主推理接口。

    请求: multipart/form-data, 字段 file (JPG/PNG/WEBP)
    响应: JSON — 见 AI推理服务对接说明 §3.1
    """
    # ---- 校验 ----
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, detail="请上传图片文件 (JPG/PNG/WEBP)")

    try:
        content = await file.read()
    except Exception:
        raise HTTPException(400, detail="无法读取上传文件")

    # ---- 校验文件大小 ----
    MIN_FILE_BYTES = 1024          # 1KB：过滤空文件/损坏文件
    MAX_FILE_BYTES = 20 * 1024 * 1024   # 20MB：防 DoS
    if len(content) < MIN_FILE_BYTES:
        raise HTTPException(400, detail=f"文件过小（{len(content)} 字节），非有效图片")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(
            413,
            detail=f"文件过大（{len(content) / 1024 / 1024:.1f} MB），最大支持 20 MB",
        )

    # ---- 解码 ----
    try:
        img = Image.open(BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(400, detail="图片格式不支持，请使用 JPG/PNG/WEBP")

    img_np = np.array(img)  # (H, W, 3) RGB

    if img_np.shape[0] < 20 or img_np.shape[1] < 20:
        raise HTTPException(422, detail="图片分辨率过低，请使用清晰图片")

    # ---- 推理 ----
    t_start = time.perf_counter()

    try:
        pipeline = get_pipeline()
        results = pipeline.classify(img_np)
    except Exception as e:
        logger.exception("推理失败")
        raise HTTPException(500, detail=f"推理失败: {str(e)}")

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)

    # ---- 无目标 ----
    if not results:
        return JSONResponse(
            status_code=422,
            content={"detail": "未检测到垃圾目标，请调整角度或光线后重拍"},
        )

    # ---- 选置信度最高的目标作为主结果 ----
    best = max(results, key=lambda r: r.confidence)

    # ---- 构建 bboxCoordinates ----
    bbox_list = []
    for r in results:
        x1, y1, x2, y2 = r.box
        bbox_list.append({
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2,
            "conf": round(r.detection_conf, 4),
            "class": "waste",
        })
    bbox_coords_str = json.dumps(bbox_list, ensure_ascii=False)

    # ---- 生成带标注框的可视化图像 ----
    try:
        best_index = results.index(best)
        annotated_bgr = pipeline.visualize(img_np, results, best_index=best_index)
        detected_image_b64 = encode_image_to_base64(annotated_bgr)
    except Exception:
        logger.exception("可视化图像生成失败")
        detected_image_b64 = None

    # ---- 构建响应 ----
    return {
        "garbageCategory": best.category_name,
        "subCategory": best.subcategory_name,
        "confidence": round(best.confidence, 4),
        "disposalAdvice": best.disposal_advice,
        "bboxCoordinates": bbox_coords_str,
        "detectedImage": detected_image_b64,
        "heatmapImage": None,
        "modelVersion": MODEL_VERSION,
        "processingTimeMs": elapsed_ms,
    }
