"""
Lớp Wrapper cho Mô hình YOLOv8 TensorRT Engine trên JetRacer.
Sử dụng PyCUDA và TensorRT Python API với CUDA Streams bất đồng bộ & Bộ nhớ Pinned Host Memory.
Hỗ trợ cơ chế Fallback tự động sang PyTorch / OpenCV DNN nếu chưa cài TensorRT / PyCUDA.
"""

import time
import numpy as np
import cv2
from typing import List, Dict, Any, Tuple

# Thử import TensorRT và PyCUDA
HAS_TRT = False
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    HAS_TRT = True
except ImportError:
    HAS_TRT = False

# Thử import PyTorch để fallback
HAS_TORCH = False
try:
    import torch
    from ultralytics import YOLO
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from config.settings import (
    CLASSES, CONF_THRESHOLD, IOU_THRESHOLD, INPUT_WIDTH, INPUT_HEIGHT
)


class TRTYolov8:
    def __init__(self, engine_path: str, conf_thresh: float = CONF_THRESHOLD, iou_thresh: float = IOU_THRESHOLD, force_mock: bool = False):
        """
        Khởi tạo bộ suy luận YOLOv8 TensorRT.
        Nếu không có TensorRT hoặc file .engine, hệ thống tự chuyển sang PyTorch / Mock Mode.
        """
        self.engine_path = engine_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_width = INPUT_WIDTH
        self.input_height = INPUT_HEIGHT
        self.num_classes = len(CLASSES)
        self.is_trt = False
        self.force_mock = force_mock

        if not force_mock and HAS_TRT and engine_path.endswith(".engine"):
            try:
                self._init_cuda_trt()
                self.is_trt = True
                print(f"[TRTYolov8] Khởi tạo thành công TensorRT Engine: {engine_path}")
            except Exception as e:
                print(f"[TRTYolov8] Lỗi khởi tạo TensorRT ({e}). Chuyển sang chế độ Fallback...")
                self._init_fallback()
        else:
            self._init_fallback()

    def _init_cuda_trt(self):
        """
        Khởi tạo CUDA Context, TensorRT Runtime, Pinned Host memory và Device memory buffers.
        """
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(self.engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.bindings = []
        self.host_inputs = []
        self.cuda_inputs = []
        self.host_outputs = []
        self.cuda_outputs = []

        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.numpytype(self.engine.get_binding_dtype(binding))
            # Cấp phát bộ nhớ Pinned (pagelocked) host memory để đạt tốc độ truyền H2D/D2H tối đa
            host_mem = cuda.pagelocked_empty(size, dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(cuda_mem))

            if self.engine.binding_is_input(binding):
                self.host_inputs.append(host_mem)
                self.cuda_inputs.append(cuda_mem)
                self.input_shape = self.engine.get_binding_shape(binding)
            else:
                self.host_outputs.append(host_mem)
                self.cuda_outputs.append(cuda_mem)
                self.output_shape = self.engine.get_binding_shape(binding)

    def _init_fallback(self):
        """
        Khởi tạo chế độ dự phòng bằng PyTorch Ultralytics YOLOv8 khi môi trường không có TRT engine.
        """
        self.is_trt = False
        if self.force_mock:
            print("[TRTYolov8] Đang thực thi ở chế độ Giả lập Siêu Tốc (Mock Mode).")
            self.fallback_model = None
            return

        print("[TRTYolov8] Khởi động chế độ dự phòng PyTorch CPU...")
        if HAS_TORCH:
            try:
                pt_path = self.engine_path.replace(".engine", ".pt")
                self.fallback_model = YOLO(pt_path if pt_path.endswith(".pt") else "yolov8n.pt")
                print(f"[TRTYolov8] Đã tải mô hình PyTorch dự phòng: {pt_path}")
            except Exception as e:
                print(f"[TRTYolov8] Không thể tải PyTorch model ({e}). Sử dụng chế độ Mock.")
                self.fallback_model = None
        else:
            print("[TRTYolov8] Không tìm thấy TensorRT hoặc PyTorch. Chạy ở chế độ Giả lập (Mock Mode).")
            self.fallback_model = None

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Tiền xử lý ảnh Letterbox: Resize giữ tỷ lệ khung hình và padding về kích thước (640, 640).
        """
        h, w = image.shape[:2]
        r = min(self.input_height / h, self.input_width / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw, dh = self.input_width - new_unpad[0], self.input_height - new_unpad[1]
        dw /= 2
        dh /= 2

        if (w, h) != new_unpad:
            resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        else:
            resized = image

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.ascontiguousarray(blob)

        return blob, r, (int(dw), int(dh))

    def postprocess(self, output: np.ndarray, ratio: float, pad: Tuple[int, int], orig_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Hậu xử lý NMS (Non-Maximum Suppression) tối ưu cho đầu ra YOLOv8.
        """
        output = np.squeeze(output)
        if output.shape[0] < output.shape[1]:
            output = output.T

        boxes = output[:, :4]
        scores = output[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        mask = confidences >= self.conf_thresh
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        dw, dh = pad
        x1 = (x1 - dw) / ratio
        y1 = (y1 - dh) / ratio
        x2 = (x2 - dw) / ratio
        y2 = (y2 - dh) / ratio

        orig_h, orig_w = orig_shape
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences.tolist(), self.conf_thresh, self.iou_thresh)

        detections = []
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            for idx in indices:
                cid = int(class_ids[idx])
                conf = float(confidences[idx])
                bx1, by1, bx2, by2 = float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])
                
                class_name = CLASSES[cid] if cid < len(CLASSES) else f"class_{cid}"
                detections.append({
                    "class_id": cid,
                    "class_name": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    "norm_bbox": [
                        round(bx1 / orig_w, 4),
                        round(by1 / orig_h, 4),
                        round(bx2 / orig_w, 4),
                        round(by2 / orig_h, 4)
                    ]
                })

        return detections

    def infer(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Thực thi toàn bộ luồng nhận diện: Tiền xử lý -> Suy luận AI -> Hậu xử lý NMS.
        """
        t0 = time.perf_counter()
        orig_shape = image.shape[:2]

        blob, ratio, pad = self.preprocess(image)
        t1 = time.perf_counter()

        if self.is_trt:
            np.copyto(self.host_inputs[0], blob.ravel())
            cuda.memcpy_htod_async(self.cuda_inputs[0], self.host_inputs[0], self.stream)
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
            cuda.memcpy_dtoh_async(self.host_outputs[0], self.cuda_outputs[0], self.stream)
            self.stream.synchronize()

            raw_output = self.host_outputs[0].reshape(self.output_shape)
            t2 = time.perf_counter()
            detections = self.postprocess(raw_output, ratio, pad, orig_shape)
            t3 = time.perf_counter()
        elif self.fallback_model is not None:
            results = self.fallback_model(image, verbose=False, conf=self.conf_thresh, iou=self.iou_thresh)[0]
            t2 = time.perf_counter()
            detections = []
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    cid = int(box.cls[0].cpu().item())
                    conf = float(box.conf[0].cpu().item())
                    xyxy = box.xyxy[0].cpu().numpy()
                    orig_h, orig_w = orig_shape
                    class_name = CLASSES[cid] if cid < len(CLASSES) else f"class_{cid}"
                    detections.append({
                        "class_id": cid,
                        "class_name": class_name,
                        "confidence": round(conf, 4),
                        "bbox": [round(float(v), 1) for v in xyxy],
                        "norm_bbox": [
                            round(xyxy[0] / orig_w, 4),
                            round(xyxy[1] / orig_h, 4),
                            round(xyxy[2] / orig_w, 4),
                            round(xyxy[3] / orig_h, 4)
                        ]
                    })
            t3 = time.perf_counter()
        else:
            # Mock mode
            t2 = time.perf_counter()
            detections = []
            t3 = time.perf_counter()

        preprocess_ms = (t1 - t0) * 1000.0
        infer_ms = (t2 - t1) * 1000.0
        postprocess_ms = (t3 - t2) * 1000.0
        total_ms = (t3 - t0) * 1000.0

        return {
            "detections": detections,
            "latency": {
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(infer_ms, 2),
                "postprocess_ms": round(postprocess_ms, 2),
                "total_ms": round(total_ms, 2)
            }
        }
