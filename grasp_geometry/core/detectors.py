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
