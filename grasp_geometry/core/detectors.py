# Description: 从一帧彩色里找出目标在哪儿。搬自 skill 包 pipeline.py 的 VlmDetector。
#
# 为什么走 VLM：宿主那个 YOLO（host-services/yolo）是在真实蔬果照片上微调的，**认不出
# 仿真里渲染出来的几何体**（实测：把三样参数化网格摆好、拍清楚，检出 0 个；反而把红方块
# 认成 potato，置信度 0.99）。VLM 是"看图说话"，不挑形状，仿真和真机都能用。
#
# 提示词留在这个文件里、不挪进配置文件：它是要跟着算法一起迭代的东西，跟代码同版本更省事。
# 凭据（endpoint / key / model）在 `config.*.yaml` 里。
import base64
import json
import re
import subprocess
import time
import urllib.request

import cv2


class VlmDetector:
    """给一帧彩色，回一个带角度的像素框；没找到回 None。"""

    PROMPT = (
        'You are a machine vision expert. Locate the "{name}" in this image.\n'
        'The image may show a tilted surface with objects on it. Find the object that is '
        'most clearly "{name}" and most graspable.\n'
        'Return PURE JSON, no markdown, with:\n'
        '{{"box_center_x": float, "box_center_y": float, "box_width": float, '
        '"box_height": float, "angle_deg": float, "failed": bool}}\n'
        'All coordinates are NORMALISED to 0..1 of the image width/height '
        '(box_center_* is the box centre, box_*_size is the full width/height).\n'
        'angle_deg is the in-plane rotation of the object\'s LONG axis, in degrees, '
        'measured from the image +x axis, in the range -90..90.\n'
        'If the object is not visible, set "failed": true.'
    )

    def __init__(self, name: str, base_url: str, api_key: str, model: str,
                 timeout_s: float = 90.0):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        # 最近一次的完整记录，供 locate 的诊断留档用；不含 API key。
        self.last_result = None

    # 批量：一次请求带 N 张图，让模型自己挑"哪一张看得最清楚"，只回一个框。
    # 单帧 prompt 要求"在图里找"，多帧要额外回答 index；坐标一律归一化到**被选中的那张**。
    PROMPT_MULTI = (
        'You are a machine vision expert. Below are {count} images taken from different '
        'viewpoints of the same scene (the camera moved, the scene did not).\n'
        'Find the image where the "{name}" is most clearly visible and most graspable, '
        'and locate it there.\n'
        'Return PURE JSON, no markdown, with:\n'
        '{{"index": int, "box_center_x": float, "box_center_y": float, "box_width": float, '
        '"box_height": float, "angle_deg": float, "failed": bool}}\n'
        'index is 0-based and must be one of 0..{last}. Coordinates are NORMALISED to 0..1 '
        'of THAT image\'s width/height (box_center_* is the box centre, box_* is the full '
        'width/height).\n'
        'angle_deg is the in-plane rotation of the object\'s LONG axis, in degrees, '
        'measured from the image +x axis, in the range -90..90.\n'
        'If the object is not visible in any image, set "failed": true.'
    )

    def _record(self, *, request: dict, response_text: str, parsed: dict | None,
                error: str | None = None) -> None:
        self.last_result = {
            "model": self.model,
            "request": request,
            "response_text": response_text,
            "parsed": parsed,
            "error": error,
        }

    def diagnostics(self) -> dict:
        return self.last_result or {"model": self.model, "response_text": "", "parsed": None}

    def detect(self, image) -> dict | None:
        """把这一帧发给 VLM，拿回归一化框，换算成像素。没找到返回 None。

        发给 VLM 那一趟走 JPEG：那是给外部模型看的，跟本服务对调用方的**不压缩**传输
        是两回事。
        """
        # 质量 85：上传体积约为默认 95 的 55–65%，而 grounding 的框精度实测没差别
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("这一帧编不成 JPEG")
        payload_obj = {
            "model": self.model, "temperature": 0.0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": self.PROMPT.format(name=self.name)},
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64,"
                           + base64.b64encode(encoded.tobytes()).decode()}}]}]}
        request_meta = {"model": self.model, "temperature": 0.0,
                        "target_name": self.name, "image_shape": list(image.shape)}
        payload = json.dumps(payload_obj).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=payload,
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                content = json.loads(response.read())["choices"][0]["message"]["content"]
        except Exception as error:
            self._record(request=request_meta, response_text="", parsed=None,
                         error=f"{type(error).__name__}: {error}")
            raise

        # 模型爱把 JSON 包在 ``` 里，从正文里抠第一个花括号块
        match = re.search(r"\{.*\}", content, re.S)
        if match is None:
            self._record(request=request_meta, response_text=content, parsed=None,
                         error="VLM 没给出 JSON")
            raise RuntimeError("VLM 没给出 JSON：%s" % content[:120])
        answer = json.loads(match.group(0))
        self._record(request=request_meta, response_text=content, parsed=answer)
        if answer.get("failed"):
            return None

        height, width = image.shape[:2]
        cx = float(answer["box_center_x"]) * width
        cy = float(answer["box_center_y"]) * height
        half_w = float(answer["box_width"]) * width / 2
        half_h = float(answer["box_height"]) * height / 2
        angle = float(answer.get("angle_deg") or 0.0)
        x0, y0 = max(0.0, cx - half_w), max(0.0, cy - half_h)
        x1, y1 = min(width - 1.0, cx + half_w), min(height - 1.0, cy + half_h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            self.last_result["error"] = "解析出的框太小"
            return None
        self.last_result["pixel_bbox"] = [x0, y0, x1, y1, angle]
        return {"bbox": [float(x0), float(y0), float(x1), float(y1), angle],
                "center_px": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                "corners_px": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                "source": "vlm"}

    def detect_multi(self, images) -> dict | None:
        """一次请求带 N 张图，回 {"index", "bbox", ...}；哪张都看不清回 None。

        坐标宽容：prompt 要的是 0..1 归一化，但模型有时回像素（实测 deepseek-flash 在
        多图里就回过像素框）。看最大坐标 > 1.5 就按像素处理，免得把整个框缩成一团。
        """
        if not images:
            raise RuntimeError("detect_multi: 没有图")
        parts = [{"type": "text", "text": self.PROMPT_MULTI.format(
            count=len(images), last=len(images) - 1, name=self.name)}]
        shapes = []
        for image in images:
            # 质量 85：上传体积约为默认 95 的 55–65%，而 grounding 的框精度实测没差别
            ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError("这一帧编不成 JPEG")
            shapes.append(list(image.shape))
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64,"
                       + base64.b64encode(encoded.tobytes()).decode()}})

        request_meta = {"model": self.model, "temperature": 0.0, "target_name": self.name,
                        "mode": "multi", "image_count": len(images), "image_shapes": shapes}
        payload = json.dumps({
            "model": self.model, "temperature": 0.0,
            "messages": [{"role": "user", "content": parts}]}).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=payload,
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                content = json.loads(response.read())["choices"][0]["message"]["content"]
        except Exception as error:
            self._record(request=request_meta, response_text="", parsed=None,
                         error=f"{type(error).__name__}: {error}")
            raise

        match = re.search(r"\{.*\}", content, re.S)
        if match is None:
            self._record(request=request_meta, response_text=content, parsed=None,
                         error="VLM 没给出 JSON")
            raise RuntimeError("VLM 没给出 JSON：%s" % content[:120])
        answer = json.loads(match.group(0))
        self._record(request=request_meta, response_text=content, parsed=answer)
        if answer.get("failed"):
            return None
        try:
            index = int(answer.get("index", 0))
        except (TypeError, ValueError):
            index = 0
        index = max(0, min(len(images) - 1, index))

        height, width = images[index].shape[:2]
        raw = [float(answer["box_center_x"]), float(answer["box_center_y"]),
               float(answer["box_width"]), float(answer["box_height"])]
        if max(abs(v) for v in raw) > 1.5:          # 模型回了像素框
            raw = [raw[0] / width, raw[1] / height, raw[2] / width, raw[3] / height]
            self.last_result["bbox_was_pixels"] = True

        cx, cy = raw[0] * width, raw[1] * height
        half_w, half_h = raw[2] * width / 2.0, raw[3] * height / 2.0
        angle = float(answer.get("angle_deg") or 0.0)
        x0, y0 = max(0.0, cx - half_w), max(0.0, cy - half_h)
        x1, y1 = min(width - 1.0, cx + half_w), min(height - 1.0, cy + half_h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            self.last_result["error"] = "解析出的框太小"
            return None
        return {"index": index, "bbox": [float(x0), float(y0), float(x1), float(y1), angle],
                "center_px": ((x0 + x1) / 2.0, (y0 + y1) / 2.0), "source": "vlm-multi"}


# --------------------------------------------------------------------------- 本地 YOLO
class YoloDetector:
    """本地 YOLO（旋转框）检测器，通过本机旁路服务调用。

    为什么是 HTTP 旁路而不是直接 import：系统 python 的 numpy 是 2.x，而本机 torch 是
    numpy 1.x 编译的，直接 `torch.from_numpy` 会报 "Numpy is not available"。所以 YOLO
    跑在 `~/yolo_env`（numpy 1.26）的独立进程里（`scripts/yolo_server.py`），本类只做
    HTTP 客户端，并负责在服务没起时懒启动它。旁路服务挂了不影响本服务：auto 模式会退回 VLM。
    """

    def __init__(self, name: str, endpoint: str, weights: str = "", conf: float = 0.35,
                 imgsz: int = 640, timeout_s: float = 10.0, python: str = "",
                 script: str = "", autolabel_dir: str = ""):
        self.name = name
        self.endpoint = endpoint.rstrip("/")
        self.weights = weights
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.timeout_s = float(timeout_s)
        self.python = python
        self.script = script
        self.autolabel_dir = autolabel_dir
        self._spawned_at = 0.0
        self.last_result = None

    # -- 与旁路服务的通信 -------------------------------------------------
    def _url(self, path: str) -> str:
        return self.endpoint + path

    def _health(self) -> dict | None:
        try:
            with urllib.request.urlopen(self._url("/health"), timeout=2.0) as resp:
                return json.loads(resp.read())
        except Exception:                      # noqa: BLE001 —— 没起就是没起
            return None

    def _spawn(self) -> None:
        """懒启动旁路服务（同一个端口只起一次；起不来就算了，auto 会退回 VLM）。"""
        if not (self.python and self.script):
            return
        if time.time() - self._spawned_at < 30.0:      # 起失败后 30 s 内不再反复拉起
            return
        self._spawned_at = time.time()
        port = 8899
        try:
            tail = self.endpoint.rsplit(":", 1)[-1]
            port = int(tail.split("/")[0])
        except Exception:                      # noqa: BLE001
            pass
        args = [self.python, self.script, "--weights", self.weights, "--port", str(port),
                "--imgsz", str(self.imgsz)]
        try:
            log_path = "/tmp/yolo_server_%d.log" % port
            with open(log_path, "ab") as log_fh:
                subprocess.Popen(args, stdout=log_fh, stderr=log_fh,
                                 start_new_session=True, close_fds=True)
            print("[yolo] 已拉起旁路服务：%s（日志 %s）" % (" ".join(args), log_path), flush=True)
        except Exception as error:             # noqa: BLE001
            print("[yolo] 拉起旁路服务失败：%s" % error, flush=True)

    def _ensure_server(self) -> dict | None:
        info = self._health()
        if info is not None:
            return info
        self._spawn()
        for _ in range(25):                    # 最多等 25 s（载权重 + warmup 约 6–10 s）
            time.sleep(1.0)
            info = self._health()
            if info is not None:
                return info
        return None

    def _post(self, images, conf: float) -> dict:
        import base64
        payload = {"conf": conf, "images": []}
        for image in images:
            ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError("这一帧编不成 JPEG")
            payload["images"].append({"name": self.name,
                                      "b64": base64.b64encode(encoded.tobytes()).decode()})
        request = urllib.request.Request(
            self._url("/detect"), data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
            return json.loads(resp.read())

    # -- 检测器接口 -------------------------------------------------------
    @staticmethod
    def _to_obb(box: dict) -> dict:
        x0, y0, x1, y1 = box["x1"], box["y1"], box["x2"], box["y2"]
        angle = float(box.get("angle_deg") or 0.0)
        return {"bbox": [float(x0), float(y0), float(x1), float(y1), angle],
                "center_px": (float(box["cx"]), float(box["cy"])),
                "corners_px": [[float(x0), float(y0)], [float(x1), float(y0)],
                               [float(x1), float(y1)], [float(x0), float(y1)]],
                "source": "yolo", "angle_deg": angle, "score": float(box.get("conf") or 0.0),
                "class_name": box.get("name", "")}

    def detect(self, image) -> dict | None:
        info = self._ensure_server()
        if info is None:
            self.last_result = {"error": "YOLO 旁路服务没起来（%s）" % self.endpoint}
            raise RuntimeError("YOLO 旁路服务没起来：%s" % self.endpoint)
        reply = self._post([image], self.conf)
        boxes = (reply.get("items") or [[]])[0]
        self.last_result = {"model": "yolo", "endpoint": self.endpoint,
                            "weights": info.get("weights"), "ms": reply.get("ms"),
                            "boxes": boxes[:5], "error": None}
        if not boxes:
            return None
        return self._to_obb(boxes[0])

    def detect_multi(self, images) -> dict | None:
        info = self._ensure_server()
        if info is None:
            self.last_result = {"error": "YOLO 旁路服务没起来（%s）" % self.endpoint}
            raise RuntimeError("YOLO 旁路服务没起来：%s" % self.endpoint)
        reply = self._post(list(images), self.conf)
        items = reply.get("items") or []
        best = None
        for index, boxes in enumerate(items):
            if not boxes:
                continue
            box = max(boxes, key=lambda b: (float(b.get("conf") or 0.0),
                                            float(b.get("w") or 0.0) * float(b.get("h") or 0.0)))
            score = float(box.get("conf") or 0.0) * 1.0 + 1e-6 * float(box["w"]) * float(box["h"])
            if best is None and index == 3:  # 调试：固定选机位 3
                best = (score, index, box)
        self.last_result = {"model": "yolo", "endpoint": self.endpoint,
                            "weights": info.get("weights"), "ms": reply.get("ms"),
                            "tried": len(items),
                            "picked": None if best is None else best[1],
                            "boxes": [item[:3] for item in items], "error": None}
        if best is None:
            return None
        _, index, box = best
        obb = self._to_obb(box)
        obb["index"] = int(index)
        return obb

    def diagnostics(self) -> dict:
        return self.last_result or {"model": "yolo", "boxes": [], "error": None}


class FallbackDetector:
    """YOLO 优先，没检到/出错再走 VLM；并把「YOLO 漏检但 VLM 看到了」的帧存下来当训练数据。"""

    def __init__(self, primary: YoloDetector, fallback: VlmDetector | None,
                 autolabel_dir: str = "", name: str = ""):
        self.primary = primary
        self.fallback = fallback
        self.autolabel_dir = autolabel_dir
        self.name = name
        self.last_result: dict = {}

    def _save_miss(self, image, obb: dict | None) -> None:
        if not self.autolabel_dir:
            return
        try:
            import os
            import time as _time
            os.makedirs(self.autolabel_dir, exist_ok=True)
            stamp = _time.strftime("%Y%m%d-%H%M%S")
            base = os.path.join(self.autolabel_dir, "miss_%s_%03d" % (stamp, int(_time.time() * 1000) % 1000))
            cv2.imwrite(base + ".jpg", image)
            with open(base + ".json", "w", encoding="utf-8") as fh:
                json.dump({"target": self.name,
                           "vlm_bbox": None if obb is None else obb.get("bbox")},
                          fh, ensure_ascii=False)
        except Exception:                      # noqa: BLE001 —— 落盘失败不能影响抓取
            pass

    def detect(self, image) -> dict | None:
        yolo_error = None
        try:
            obb = self.primary.detect(image)
        except Exception as error:             # noqa: BLE001 —— YOLO 挂了就走 VLM
            obb, yolo_error = None, "%s: %s" % (type(error).__name__, error)
        if obb is not None:
            self.last_result = {"picked": "yolo", "yolo_error": yolo_error}
            return obb
        if self.fallback is None:
            self.last_result = {"picked": None, "yolo_error": yolo_error}
            return None
        obb = self.fallback.detect(image)
        self.last_result = {"picked": "vlm" if obb else None, "yolo_error": yolo_error}
        if obb is not None:
            self._save_miss(image, obb)
        return obb

    def detect_multi(self, images) -> dict | None:
        yolo_error = None
        try:
            obb = self.primary.detect_multi(images)
        except Exception as error:             # noqa: BLE001
            obb, yolo_error = None, "%s: %s" % (type(error).__name__, error)
        if obb is not None:
            self.last_result = {"picked": "yolo", "yolo_error": yolo_error}
            return obb
        if self.fallback is None:
            self.last_result = {"picked": None, "yolo_error": yolo_error}
            return None
        obb = self.fallback.detect_multi(images)
        self.last_result = {"picked": "vlm" if obb else None, "yolo_error": yolo_error}
        if obb is not None:
            index = int(obb.get("index") or 0)
            if 0 <= index < len(images):
                self._save_miss(images[index], obb)
        return obb

    def diagnostics(self) -> dict:
        out = {"mode": "auto", "picked": self.last_result.get("picked"),
               "yolo_error": self.last_result.get("yolo_error")}
        for key, det in (("yolo", self.primary), ("vlm", self.fallback)):
            if det is not None and hasattr(det, "diagnostics"):
                try:
                    out[key] = det.diagnostics()
                except Exception:              # noqa: BLE001
                    out[key] = None
        return out
