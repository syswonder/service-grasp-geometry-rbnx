# SPDX-License-Identifier: MulanPSL-2.0
"""grasp_geometry 的 atlas 桥：能力声明 + 生命周期 + 一次 locate 的编排。

本包只做"感知服务"该做的事：从相机原语取最新一帧 RGB-D，跑深度几何，
把**相机系**的几何量交出去。它不碰机械臂、不碰底盘、不做像素→基座的
坐标变换（那一步由调用方乘一次 TF/标定）。

能力面：
    robonix/service/perception/grasp_geometry/locate   （MCP + gRPC）
生命周期：
    CMD_INIT      解析 config、解析相机话题、建订阅、等首帧
    CMD_ACTIVATE  幂等：已就绪就什么都不做
    CMD_SHUTDOWN  放订阅

与 service/perception/grasp_pose 的区别：那个吃 bbox、用 2D 单应 + 固定桌面高
给一个垂直抓取位姿；本服务吃"目标名/可选框"、用深度图分离承托面与物体顶面，
输出几何量，不依赖固定台面高度。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from robonix_api import ATLAS, Err, Ok, Service

from grasp_geometry_mcp import (Capture_Request, Capture_Response,
                                LocateBatch_Request, LocateBatch_Response,
                                Locate_Request, Locate_Response)

from .camera import CameraFeed, FrameUnavailable
from .config import Config
from .core.detectors import FallbackDetector, VlmDetector, YoloDetector
from .core.locate import locate as locate_core

log = logging.getLogger("grasp_geometry")

NAMESPACE = "robonix/service/perception/grasp_geometry"
LOCATE_ID = NAMESPACE + "/locate"
CAPTURE_ID = NAMESPACE + "/capture"
LOCATE_BATCH_ID = NAMESPACE + "/locate_batch"

service = Service(id="grasp_geometry", namespace=NAMESPACE)

_PKG_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_DIR = _PKG_ROOT / "rbnx-build" / "data" / "grasp_geometry_logs"


class _Runtime:
    """进程内状态。只有 on_init 写它；locate 只读。"""

    config: Config | None = None
    camera: CameraFeed | None = None
    started: bool = False
    locate_lock: threading.Lock = threading.Lock()
    init_lock: threading.Lock = threading.Lock()
    # 批量测量用：capture 钉住的帧（RGB-D 原帧），FIFO，最多 _MAX_SNAPSHOTS 帧。
    snapshots: "OrderedDict[str, dict]" = OrderedDict()
    snapshots_lock: threading.Lock = threading.Lock()


# 多机位快拍：每个机位一组（默认 8 帧），4 个机位要 32 帧同时活着才能最后一起量，
# 再留出改取景等零散帧。一帧 RGB-D 约 4.6 MB，48 帧约 220 MB。
_MAX_SNAPSHOTS = 48
_DEFAULT_BATCH_IMAGES = 6
_MAX_BATCH_IMAGES = 8


_state = _Runtime()


# ─────────────────────────────────────────────────────────── 生命周期


@service.on_init
def on_init(raw_config: dict) -> Ok | Err:
    """解析配置、绑定相机、开始缓存帧。可重入（幂等）。"""
    with _state.init_lock:
        if _state.started:
            log.info("on_init 重入：已就绪，只更新配置不重建订阅")
            return Ok()
        try:
            config = Config.from_dict(raw_config)
        except ValueError as error:
            log.error("配置非法：%s", error)
            return Err(f"配置非法：{error}")

        _state.config = config
        camera = CameraFeed(service, config)
        try:
            camera.start()
        except Exception as error:                   # noqa: BLE001 —— INIT 失败要如实报
            log.error("相机绑定失败：%s", error)
            return Err(f"相机绑定失败：{type(error).__name__}: {error}")
        _state.camera = camera
        _state.started = True
        log.info("grasp_geometry 就绪：top_point_source=%s depth_units_mm=%s max_range_m=%s log_dir=%s",
                 config.top_point_source, config.depth_units_mm, config.max_range_m,
                 str(log_dir(config)))
        return Ok()


@service.on_activate
def on_activate() -> Ok | Err:
    """服务在 INIT 里已经拿到热资源；ACTIVATE 幂等。"""
    if not _state.started:
        return Err("grasp_geometry 未初始化：先收到 CMD_INIT")
    return Ok()


@service.on_shutdown
def on_shutdown() -> None:
    if _state.camera is not None:
        try:
            _state.camera.stop()
        except Exception:                            # noqa: BLE001
            log.exception("停相机订阅时出错")
        _state.camera = None
    _state.started = False


# ─────────────────────────────────────────────────────────── locate


def _parse_box(box_text: str) -> list[float] | None:
    text = (box_text or "").strip()
    if not text:
        return None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"box 不是合法 JSON：{error}") from error
    if not isinstance(raw, list) or len(raw) not in (4, 5):
        raise ValueError("box 要是 4 或 5 个数的数组 [x0,y0,x1,y1(,angle_deg)]")
    box = [float(v) for v in raw]
    if len(box) == 4:
        box.append(0.0)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"box 的 x1/y1 必须大于 x0/y0：{box}")
    return box


def _draw_boxes(image, boxes):
    """在图上画 OBB（cx,cy,w,h,angle_deg）+ 置信度，返回新图。"""
    try:
        out = image.copy()
        for box in boxes or []:
            cx, cy = float(box.get("cx", 0)), float(box.get("cy", 0))
            w, h = float(box.get("w", 0)), float(box.get("h", 0))
            if w <= 0 or h <= 0:
                continue
            angle = float(box.get("angle_deg") or 0.0)
            pts = cv2.boxPoints(((cx, cy), (w, h), angle)).astype("int32")
            conf = float(box.get("conf") or 0.0)
            color = (60, 220, 60) if conf >= 0.5 else (40, 190, 240)
            cv2.polylines(out, [pts], True, color, 2)
            label = "%s %.2f %.0fdeg" % (box.get("name") or "?", conf, angle)
            x, y = int(pts[:, 0].min()), max(16, int(pts[:, 1].min()) - 6)
            cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return out
    except Exception:                          # noqa: BLE001 —— 画图失败不能影响抓取
        return image


def _depth_preview(depth, boxes, chosen: bool = False, label: str = ""):
    """深度图（毫米，0=无效）伪彩色预览 + 检测框。只看图用；量数据以 .npy 为准。"""
    try:
        depth = np.asarray(depth)
        valid = np.isfinite(depth) & (depth > 0)
        color = np.zeros(depth.shape + (3,), dtype=np.uint8)
        if valid.any():
            lo, hi = np.percentile(depth[valid], [2.0, 98.0])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                hi = lo + 1.0
            gray = np.zeros(depth.shape, dtype=np.uint8)
            gray[valid] = np.clip((depth[valid] - lo) / (hi - lo), 0, 1) * 255
            color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
            text = "depth mm %.0f..%.0f" % (lo, hi)
        else:
            text = "depth: no valid pixels"
        color = _draw_boxes(color, boxes)
        cv2.putText(color, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(color, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if chosen:
            cv2.rectangle(color, (0, 0), (color.shape[1] - 1, color.shape[0] - 1),
                          (0, 215, 255), 6)
            cv2.putText(color, "CHOSEN %s" % label, (10, color.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(color, "CHOSEN %s" % label, (10, color.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2, cv2.LINE_AA)
        return color
    except Exception:                      # noqa: BLE001 —— 预览失败不影响抓取
        return np.zeros(depth.shape + (3,), dtype=np.uint8)


def _save_batch_shots(config, target: str, shots, detector, found):
    """把「这一次批量观察」的每一张图 + 深度 + 每张的检测框/置信度落盘，方便事后回看。

    目录：<log_dir 的同级>/batches/<YYYYmmdd-HHMMSS>-<request>/，含
        boxes.json            每张的框（置信度/角度/中心）、位姿标签、帧时间、选中第几张、耗时
        N_<snapshot_id>.jpg   画好框的原图（选中那张带 CHOSEN 边框）
        N_<snapshot_id>_depth.npy  原始深度（毫米，0=无效）
        N_<snapshot_id>_depth.png  深度伪彩色预览（框也画上，只看图用）
    """
    try:
        import os
        import time as _time
        base_dir = os.path.join(os.path.dirname(os.path.abspath(config.log_dir)), "batches")
        stamp = _time.strftime("%Y%m%d-%H%M%S")
        out_dir = os.path.join(base_dir, "%s-%s" % (stamp, uuid.uuid4().hex[:6]))
        os.makedirs(out_dir, exist_ok=True)

        diag = detector.diagnostics() if hasattr(detector, "diagnostics") else {}
        per_image = []
        yolo = diag.get("yolo") if isinstance(diag, dict) else None
        # 两个检测器的诊断结构：裸 YoloDetector 把每张图的框放在顶层 `boxes`；
        # FallbackDetector（YOLO+VLM）把它们套在 `yolo.boxes` 下。
        boxes_per_image = ((yolo or {}).get("boxes")
                           or (diag.get("boxes") if isinstance(diag, dict) else None)
                           or [])
        yolo_ms = diag.get("ms") if isinstance(diag, dict) else None
        if yolo_ms is None and isinstance(yolo, dict):
            yolo_ms = yolo.get("ms")
        detector_name = None
        if isinstance(diag, dict):
            detector_name = diag.get("model") or diag.get("mode")
            if detector_name is None and isinstance(yolo, dict):
                detector_name = yolo.get("model")
        chosen_index = int(found["index"]) if found else -1
        for index, (snapshot_id, shot) in enumerate(shots):
            boxes = boxes_per_image[index] if index < len(boxes_per_image) else []
            label = str(shot.get("label") or "")
            chosen = index == chosen_index
            image = _draw_boxes(shot["rgb"], boxes)
            if chosen:
                cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1),
                              (0, 215, 255), 6)
                cv2.putText(image, "CHOSEN %s" % label, (10, image.shape[0] - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, "CHOSEN %s" % label, (10, image.shape[0] - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(out_dir, "%d_%s.jpg" % (index, snapshot_id)),
                        image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            depth_name = "%d_%s_depth.npy" % (index, snapshot_id)
            np.save(os.path.join(out_dir, depth_name), np.asarray(shot["depth"]))
            cv2.imwrite(os.path.join(out_dir, "%d_%s_depth.png" % (index, snapshot_id)),
                        _depth_preview(shot["depth"], boxes, chosen, label))
            per_image.append({"index": index, "snapshot_id": snapshot_id,
                              "label": label, "captured_at": shot.get("captured_at"),
                              "chosen": chosen,
                              "boxes": boxes, "n_boxes": len(boxes),
                              "best_conf": max([float(b.get("conf") or 0) for b in boxes], default=0.0),
                              "frame_id": shot.get("frame_id") or "",
                              "depth_file": depth_name})

        summary = {"target": target, "saved_at": stamp, "n_shots": len(per_image),
                   "detector": detector_name,
                   "picked": diag.get("picked") if isinstance(diag, dict) else None,
                   "yolo_ms": yolo_ms,
                   "chosen_index": (chosen_index if chosen_index >= 0 else None),
                   "chosen_snapshot_id": (shots[chosen_index][0] if chosen_index >= 0 else None),
                   "chosen_label": (per_image[chosen_index]["label"] if chosen_index >= 0 else None),
                   "images": per_image}
        with open(os.path.join(out_dir, "boxes.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

        # 只留最近 1000 批，别把磁盘塞满（每批现在含深度，约 10 MB 级，1000 批约 10 GB）
        try:
            subdirs = sorted(d for d in os.listdir(base_dir)
                             if os.path.isdir(os.path.join(base_dir, d)))
            for stale in subdirs[:-1000]:
                import shutil
                shutil.rmtree(os.path.join(base_dir, stale), ignore_errors=True)
        except Exception:                      # noqa: BLE001
            pass
        log.info("批量观察落盘：%s（%d 张 + 深度，选中第 %s 张）", out_dir, len(per_image),
                 summary["chosen_index"])
        return out_dir
    except Exception as error:                 # noqa: BLE001 —— 落盘失败不能影响抓取
        log.warning("批量观察落盘失败：%s: %s", type(error).__name__, error)
        return ""


def _save_batch_selected(out_dir, target: str, shots, index, found, payload):
    """把「选中了哪一帧 + 那一帧算出来的几何」单独写一份，和帧放一起。"""
    try:
        import os
        if not out_dir:
            return
        if 0 <= index < len(shots):
            snapshot_id, shot = shots[index]
            label = shot.get("label") or ""
            frame_id = shot.get("frame_id") or ""
            captured_at = shot.get("captured_at")
        else:
            snapshot_id, label, frame_id, captured_at = "", "", "", None
        data = {"target": target, "chosen_index": int(index),
                "snapshot_id": snapshot_id, "label": label,
                "frame_id": frame_id, "captured_at": captured_at,
                "bbox": (list(found.get("bbox") or []) if found else None),
                "result": payload}
        with open(os.path.join(out_dir, "selected.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=_json_default)
    except Exception as error:                 # noqa: BLE001 —— 落盘失败不能影响抓取
        log.warning("批量选中记录落盘失败：%s: %s", type(error).__name__, error)


def _make_detector(config, target: str):
    """按 config.detector 组装检测器：vlm / yolo / auto（YOLO 优先，没检到退 VLM）。"""
    mode = getattr(config, "detector", "auto") or "auto"
    vlm = None
    if config.vlm_base_url and config.vlm_api_key and config.vlm_model:
        vlm = VlmDetector(name=target, base_url=config.vlm_base_url,
                          api_key=config.vlm_api_key, model=config.vlm_model,
                          timeout_s=config.vlm_timeout_s)
    if mode == "vlm":
        return vlm
    yolo = None
    if getattr(config, "yolo_weights", ""):
        yolo = YoloDetector(name=target, endpoint=config.yolo_endpoint,
                            weights=config.yolo_weights, conf=config.yolo_conf,
                            imgsz=config.yolo_imgsz,
                            python=config.yolo_python, script=config.yolo_server_script,
                            autolabel_dir=config.yolo_autolabel_dir)
    if mode == "yolo":
        return yolo
    if yolo is not None and vlm is not None:
        chosen = FallbackDetector(yolo, vlm, autolabel_dir=config.yolo_autolabel_dir, name=target)
    else:
        chosen = yolo or vlm
    log.info("检测器：detector=%s → %s（YOLO=%s，VLM=%s）", mode,
             type(chosen).__name__ if chosen is not None else "无",
             "有" if yolo is not None else "无", "有" if vlm is not None else "无")
    return chosen


def _locate_impl(target: str, box_text: str) -> dict:
    """一次完整的 locate。返回 {"success","message","result_json"}。"""
    config = _state.config
    if config is None or not _state.started:
        return _failure("服务还没初始化（没有收到 CMD_INIT）")

    if not _state.locate_lock.acquire(blocking=False):
        return _failure("上一次 locate 还没处理完（服务一次只处理一个请求）")
    try:
        started = time.monotonic()
        try:
            box = _parse_box(box_text)
        except ValueError as error:
            return _failure(f"请求非法：{error}")

        target = (target or "").strip()
        if box is None and not target:
            return _failure("请求非法：target 和 box 至少给一个（不给 box 时用 target 做检测）")

        try:
            rgb, depth, frame_id = _state.camera.latest()
        except FrameUnavailable as error:
            return _failure(str(error))

        request_id = uuid.uuid4().hex[:12]
        detector = None
        if box is None:
            detector = _make_detector(config, target)
            if detector is None:
                return _failure(
                    "没给 box 且没有可用检测器：config.detector=%s，"
                    "YOLO 需要 config.yolo_weights，VLM 需要 vlm_base_url/vlm_api_key/vlm_model"
                    % getattr(config, "detector", "auto"))

        sink: dict = {}
        try:
            measured = locate_core(
                rgb=rgb, depth=depth,
                camera_matrix=np.asarray(config.camera_matrix, dtype=float),
                dist_coeffs=np.asarray(config.dist_coeffs, dtype=float),
                target=target, box=box, detector=detector,
                top_point_source=config.top_point_source,
                max_range_m=(config.max_range_m or None),
                debug_sink=sink,
            )
        except Exception as error:                   # noqa: BLE001 —— 算不出来要如实报
            detail = traceback.format_exc()
            _write_artifacts(request_id, config, rgb, depth, target, box,
                             result=None, detector=detector, error=detail)
            log.error("→ %s locate 抛异常：%s: %s", request_id, type(error).__name__, error)
            return _failure(f"{type(error).__name__}: {error}", request_id=request_id)

        elapsed_ms = (time.monotonic() - started) * 1000.0
        if not measured.get("ok"):
            why = str(measured.get("why") or "这一眼没量出来")
            _write_artifacts(request_id, config, rgb, depth, target, box,
                             result=measured, detector=detector)
            log.warning("→ %s 没量出来：%s（%.0f ms）", request_id, why, elapsed_ms)
            return _failure(why, request_id=request_id)

        payload = dict(measured)
        payload["frame_id"] = frame_id or config.frame_id
        payload["request_id"] = request_id
        payload["elapsed_ms"] = round(elapsed_ms, 1)
        payload["frame_shape"] = {"rgb": list(rgb.shape), "depth": list(depth.shape)}
        _write_artifacts(request_id, config, rgb, depth, target, box,
                         result=payload, detector=detector)
        log.info("→ %s ok 顶面=%s 宽=%s 用时=%.0fms",
                 request_id, _fmt_point(payload.get("top_point")),
                 payload.get("footprint_width"), elapsed_ms)
        return {
            "success": True,
            "message": "",
            "result_json": json.dumps(payload, ensure_ascii=False, default=_json_default),
        }
    finally:
        _state.locate_lock.release()


def _failure(message: str, request_id: str = "") -> dict:
    payload = {"ok": False, "why": message, "request_id": request_id}
    return {"success": False, "message": message,
            "snapshot_id": "", "frame_id": "", "captured_at": 0.0,
            "best_index": -1,
            "result_json": json.dumps(payload, ensure_ascii=False, default=_json_default)}


# ─────────────────────────────────────────────────────────── capture / locate_batch
#
# 批量测量的分工：技能每走一个观察位就 capture 一次（把"此刻最新的 RGB-D"复制一份钉住），
# 全部走完再 locate_batch 一次请求带多张图问 VLM"哪张最清楚"，然后只对那张跑深度几何。
# 帧存在服务进程内存里，不落盘到调用方；服务重启就没了（调用方拿不到帧是硬错误，不兜底）。


def _capture_impl(label: str) -> dict:
    """钉住当前最新一帧，回 snapshot_id。"""
    if _state.config is None or not _state.started:
        return _failure("服务还没初始化（没有收到 CMD_INIT）")
    try:
        rgb, depth, frame_id = _state.camera.latest()
    except FrameUnavailable as error:
        return _failure(f"钉不住帧：{error}")

    snapshot_id = uuid.uuid4().hex[:10]
    captured_at = time.monotonic()
    with _state.snapshots_lock:
        _state.snapshots[snapshot_id] = {
            "rgb": np.array(rgb, copy=True),
            "depth": np.array(depth, copy=True),
            "frame_id": frame_id,
            "captured_at": captured_at,
            "label": (label or "").strip(),
        }
        while len(_state.snapshots) > _MAX_SNAPSHOTS:
            _state.snapshots.popitem(last=False)

    log.info("→ capture %s（%s）：%dx%d frame_id=%s",
             snapshot_id, (label or "-"), rgb.shape[1], rgb.shape[0], frame_id)
    payload = {"ok": True, "snapshot_id": snapshot_id, "frame_id": frame_id,
               "captured_at": round(captured_at, 3), "label": (label or "").strip()}
    return {"success": True, "message": "", "snapshot_id": snapshot_id,
            "frame_id": frame_id, "captured_at": "%.3f" % captured_at,
            "result_json": json.dumps(payload, ensure_ascii=False, default=_json_default)}


_FUSE_MIN_GAP_PCT = 1.5     # 相邻帧无效掩码差小于它 = 同一姿态（指头没动），融进去没意义


def _fuse_batch_depths(shots):
    """同一相机位姿的多帧深度 -> 去重 + 逐像素中值融合。

    指头在深度图里是缺口；各帧指头位置不同，逐像素取中值就把被挡住的地方补回来。
    先去重：无效掩码和上一张几乎一样的帧直接丢（夹爪命令有延迟，连拍里常有几帧
    指头根本没动）。返回 (uint16 融合深度, info)。
    """
    kept = []
    dropped = []
    for snapshot_id, shot in shots:
        depth = np.asarray(shot["depth"])
        invalid = depth == 0
        if kept:
            gap = float(np.logical_xor(invalid, kept[-1][2]).mean()) * 100.0
            if gap < _FUSE_MIN_GAP_PCT:
                dropped.append(snapshot_id)
                continue
        kept.append((depth, snapshot_id, invalid))
    stack = np.stack([item[0].astype(np.float64) for item in kept])
    valid = stack > 0
    with np.errstate(invalid="ignore"):
        median = np.nanmedian(np.where(valid, stack, np.nan), axis=0)
    fused = np.zeros(stack.shape[1:], dtype=np.uint16)
    have = valid.sum(axis=0) > 0
    fused[have] = np.round(median[have]).astype(np.uint16)
    info = {"frames": len(shots), "kept": len(kept), "dropped": dropped,
            "invalid_pct": round(100.0 * float((fused == 0).mean()), 3)}
    return fused, info


def _locate_batch_impl(target: str, snapshot_ids_text: str, max_images: int,
                       fuse: bool = False, fuse_groups_text: str = "") -> dict:
    """多帧一次问 VLM，挑出最好的一帧，再对它跑一次深度几何。

    `fuse=True` 时不走"只量一帧"：把这一串帧（同一相机位姿拍的多帧，见技能的夹爪
    开合快拍）去重后逐像素取中值，在融合深度上跑几何——指头挡住的地方能在别的帧里
    补回来。框仍取第一帧的检测结果。

    `fuse_groups_text` 是按机位分好组的帧（JSON：`[["a1","a2"], ...]`，与 snapshot_ids
    一一对应）：只融合**被选中**那一组，不同机位的深度不能混着取中值。
    """
    config = _state.config
    if config is None or not _state.started:
        return _failure("服务还没初始化（没有收到 CMD_INIT）")

    try:
        raw_ids = json.loads(snapshot_ids_text or "[]")
    except json.JSONDecodeError as error:
        return _failure(f"snapshot_ids 不是合法 JSON 列表：{error}")
    if not isinstance(raw_ids, list) or not raw_ids:
        return _failure("snapshot_ids 要是非空的字符串列表（先调 capture 钉帧）")
    ids = [str(v) for v in raw_ids]

    groups = None
    if (fuse_groups_text or "").strip():
        try:
            raw_groups = json.loads(fuse_groups_text)
        except json.JSONDecodeError as error:
            return _failure(f"fuse_groups 不是合法 JSON：{error}")
        if not isinstance(raw_groups, list) or not raw_groups:
            return _failure("fuse_groups 要是非空的列表（每个机位一组 snapshot_id）")
        groups = []
        for group in raw_groups:
            if not isinstance(group, list) or not group:
                return _failure("fuse_groups 的每一项都要是非空的 snapshot_id 列表")
            groups.append([str(v) for v in group])
        if len(groups) != len(ids):
            return _failure(f"fuse_groups 有 {len(groups)} 组，snapshot_ids 有 {len(ids)} 个"
                            "（要一一对应）")

    with _state.snapshots_lock:
        shots = [(sid, _state.snapshots.get(sid)) for sid in ids]
        group_shots = None
        if groups is not None:
            group_shots = [[(sid, _state.snapshots.get(sid)) for sid in group]
                           for group in groups]
    missing = [sid for sid, shot in shots if shot is None]
    if group_shots is not None:
        missing += [sid for group in group_shots for sid, shot in group if shot is None]
    missing = list(dict.fromkeys(missing))
    if missing:
        return _failure(f"这些 snapshot 不存在或已被挤掉（最多留 {_MAX_SNAPSHOTS} 帧）：{missing}")
    shots = [(sid, shot) for sid, shot in shots if shot is not None]
    if group_shots is not None:
        group_shots = [[(sid, shot) for sid, shot in group if shot is not None]
                       for group in group_shots]

    limit = int(max_images) if int(max_images) > 0 else _DEFAULT_BATCH_IMAGES
    limit = max(1, min(_MAX_BATCH_IMAGES, limit))
    shots = shots[:limit]
    if group_shots is not None:
        group_shots = group_shots[:limit]

    target = (target or "").strip()
    if not target:
        return _failure("请求非法：批量检测必须给 target（没有 box 直通模式）")
    detector = _make_detector(config, target)
    if detector is None:
        return _failure("没有可用检测器（config.detector=%s）：YOLO 需要 yolo_weights，VLM 需要凭据"
                        % getattr(config, "detector", "auto"))

    if not _state.locate_lock.acquire(blocking=False):
        return _failure("上一次 locate/locate_batch 还没处理完（服务一次只处理一个请求）")
    try:
        started = time.monotonic()
        # 每个机位一张代表图一起送检，由检测器挑最好的一站——多机位的意义就在这里；
        # 选中哪站就融合哪站的帧组（fuse_groups），不同机位的深度不能混着取中值。
        images = [shot["rgb"] for _, shot in shots]
        try:
            found = detector.detect_multi(images)
        except Exception as error:                   # noqa: BLE001 —— 送检失败要如实报
            log.error("→ 批量检测抛异常：%s: %s", type(error).__name__, error)
            return _failure(f"{type(error).__name__}: {error}")
        vlm_ms = (time.monotonic() - started) * 1000.0
        batch_dir = _save_batch_shots(config, target, shots, detector, found)

        if found is None:
            why = "批量看了 %d 张都没找到目标" % len(images)
            log.warning("→ 批量检测失败：%s", why)
            payload = {"ok": False, "why": why, "tried": len(images),
                       "vlm_ms": round(vlm_ms, 1), "batch_dir": batch_dir,
                       "vlm_raw": detector.diagnostics().get("parsed")}
            _save_batch_selected(batch_dir, target, shots, -1, None, payload)
            return {"success": False, "message": why, "snapshot_id": "", "best_index": -1,
                    "result_json": json.dumps(payload, ensure_ascii=False, default=_json_default)}

        index = int(found["index"])
        snapshot_id, shot = shots[index]
        geometry_depth = shot["depth"]
        fuse_info = None
        if group_shots is not None:
            fused_shots = group_shots[index]
            geometry_depth, fuse_info = _fuse_batch_depths(fused_shots)
            fuse_info["group_index"] = index
            fuse_info["group_ids"] = [sid for sid, _ in fused_shots]
        elif fuse:
            geometry_depth, fuse_info = _fuse_batch_depths(shots)
        if fuse_info is not None:
            log.info("→ 融合快拍%s：%d 帧，去重后 %d 帧，融合无效 %.2f%%",
                     ("（机位 %d）" % index) if group_shots is not None else "",
                     fuse_info["frames"], fuse_info["kept"], fuse_info["invalid_pct"])
            if fuse_info["kept"] < 2:
                log.warning("→ 融合快拍去重后只剩 %d 帧，结果等同于单帧",
                            fuse_info["kept"])
            if batch_dir:
                try:
                    np.save(os.path.join(batch_dir, "fused_depth.npy"), geometry_depth)
                except Exception as error:           # noqa: BLE001 —— 留档失败不影响测量
                    log.warning("→ 融合深度落盘失败：%s", error)
        sink: dict = {}
        measured = locate_core(
            rgb=shot["rgb"], depth=geometry_depth,
            camera_matrix=np.asarray(config.camera_matrix, dtype=float),
            dist_coeffs=np.asarray(config.dist_coeffs, dtype=float),
            target=target, box=list(found["bbox"]), detector=None,
            top_point_source=config.top_point_source,
            max_range_m=(config.max_range_m or None),
            debug_sink=sink,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        request_id = uuid.uuid4().hex[:12]

        if not measured.get("ok"):
            why = str(measured.get("why") or "选中那一帧没量出来")
            measured["batch"] = {"index": index, "snapshot_id": snapshot_id,
                                 "tried": len(images), "vlm_ms": round(vlm_ms, 1),
                                 "batch_dir": batch_dir,
                                 "vlm": detector.diagnostics().get("parsed")}
            measured["batch_dir"] = batch_dir
            if fuse_info is not None:
                measured["fuse"] = fuse_info
            _save_batch_selected(batch_dir, target, shots, index, found, measured)
            _write_artifacts(request_id, config, shot["rgb"], geometry_depth, target,
                             list(found["bbox"]), result=measured, detector=detector)
            log.warning("→ %s 批量选中第 %d 帧（%s）但没量出来：%s（%.0f ms）",
                        request_id, index, snapshot_id, why, elapsed_ms)
            return {"success": False, "message": why, "snapshot_id": snapshot_id,
                    "best_index": index,
                    "result_json": json.dumps(measured, ensure_ascii=False,
                                              default=_json_default)}

        payload = dict(measured)
        payload["frame_id"] = shot["frame_id"] or config.frame_id
        payload["request_id"] = request_id
        payload["elapsed_ms"] = round(elapsed_ms, 1)
        payload["frame_shape"] = {"rgb": list(shot["rgb"].shape),
                                  "depth": list(shot["depth"].shape)}
        payload["batch"] = {"index": index, "snapshot_id": snapshot_id,
                            "tried": len(images), "vlm_ms": round(vlm_ms, 1),
                            "batch_dir": batch_dir,
                            "vlm": detector.diagnostics().get("parsed")}
        payload["batch_dir"] = batch_dir
        if fuse_info is not None:
            payload["fuse"] = fuse_info
        _save_batch_selected(batch_dir, target, shots, index, found, payload)
        _write_artifacts(request_id, config, shot["rgb"], geometry_depth, target,
                         list(found["bbox"]), result=payload, detector=detector)
        log.info("→ %s ok（批量 %d 张选中第 %d 帧 %s）顶面=%s 宽=%s 用时=%.0fms",
                 request_id, len(images), index, snapshot_id,
                 _fmt_point(payload.get("top_point")), payload.get("footprint_width"),
                 elapsed_ms)
        return {"success": True, "message": "", "snapshot_id": snapshot_id,
                "best_index": index,
                "result_json": json.dumps(payload, ensure_ascii=False, default=_json_default)}
    finally:
        _state.locate_lock.release()


# ─────────────────────────────────────────────────────────── 能力面


@service.mcp(LOCATE_ID)
def locate_mcp(request: Locate_Request) -> Locate_Response:
    """量一次目标物体的抓取几何（相机系）。

    服务自己从相机原语取最新一帧 RGB-D；`target` 是开放词表目标名（服务用 VLM
    检测），`box` 给了就跳过检测。返回 `result_json`：
    top_point / support{point,normal} / long_axis / closing / footprint_width /
    bbox / frame_id / request_id / diagnostics。

    结果是**相机系**；要落到基座系由调用方乘一次标定/TF。量不出来时 success=false，
    不会返回凑合的值——调用方应如实报错或换个观察位再看，不要拿旧值兜底。
    """
    result = _locate_impl(request.target, request.box)
    return Locate_Response(success=result["success"],
                           message=result["message"],
                           result_json=result["result_json"])


@service.grpc(LOCATE_ID)
def locate_grpc(request, context):                   # noqa: ARG001 —— gRPC 约定
    """同 locate_mcp，gRPC 传输。"""
    from grasp_geometry_pb2 import Locate_Response as PbLocateResponse

    result = _locate_impl(request.target, request.box)
    return PbLocateResponse(success=result["success"],
                            message=result["message"],
                            result_json=result["result_json"])


# ─────────────────────────────────────────────────────────── 批量能力面


@service.mcp(CAPTURE_ID)
def capture_mcp(request: Capture_Request) -> Capture_Response:
    """把"此刻最新的 RGB-D"钉住存进服务内存，返回 snapshot_id。

    批量测量的第一步：技能在观察位做夹爪开合快拍时逐帧调用（`label` 只是给人看的
    记号），各机位拍完再调 `locate_batch` 一次送 VLM。最多留 48 帧（4 个机位 × 8 帧
    还够余量），超出按 FIFO 挤掉最旧的；服务重启后帧就没了。
    """
    result = _capture_impl(request.label)
    return Capture_Response(success=result["success"], message=result["message"],
                            snapshot_id=result["snapshot_id"], frame_id=result["frame_id"],
                            captured_at=result["captured_at"])


@service.grpc(CAPTURE_ID)
def capture_grpc(request, context):                  # noqa: ARG001 —— gRPC 约定
    """同 capture_mcp，gRPC 传输。"""
    from grasp_geometry_pb2 import Capture_Response as PbCaptureResponse

    result = _capture_impl(request.label)
    return PbCaptureResponse(success=result["success"], message=result["message"],
                             snapshot_id=result["snapshot_id"], frame_id=result["frame_id"],
                             captured_at=result["captured_at"])


@service.mcp(LOCATE_BATCH_ID)
def locate_batch_mcp(request: LocateBatch_Request) -> LocateBatch_Response:
    """拿一串 capture 钉住的帧，**一次请求带多张图**问 VLM"哪张最清楚"，再量那一帧。

    `snapshot_ids` 是 JSON 字符串列表，顺序即优先级；`max_images` <=0 用默认 6（硬上限 8）。
    返回的 `result_json` 与 `locate` 同字段，另加 `batch: {index, snapshot_id, tried,
    vlm_ms, vlm}`；`best_index` / `snapshot_id` 指出被选中的那一帧。
    一张都没看清时 success=false，不会拿别的帧凑——调用方该如实报"没看到"。
    """
    result = _locate_batch_impl(
        request.target, request.snapshot_ids, request.max_images,
        fuse=bool(getattr(request, "fuse", False)),
        fuse_groups_text=str(getattr(request, "fuse_groups", "") or ""))
    return LocateBatch_Response(success=result.get("success", False),
                                message=result.get("message", ""),
                                result_json=result.get("result_json", "{}"),
                                snapshot_id=result.get("snapshot_id", ""),
                                best_index=result.get("best_index", -1))


@service.grpc(LOCATE_BATCH_ID)
def locate_batch_grpc(request, context):             # noqa: ARG001 —— gRPC 约定
    """同 locate_batch_mcp，gRPC 传输。"""
    from grasp_geometry_pb2 import LocateBatch_Response as PbLocateBatchResponse

    result = _locate_batch_impl(
        request.target, request.snapshot_ids, request.max_images,
        fuse=bool(getattr(request, "fuse", False)),
        fuse_groups_text=str(getattr(request, "fuse_groups", "") or ""))
    return PbLocateBatchResponse(success=result.get("success", False),
                                 message=result.get("message", ""),
                                 result_json=result.get("result_json", "{}"),
                                 snapshot_id=result.get("snapshot_id", ""),
                                 best_index=result.get("best_index", -1))


# ─────────────────────────────────────────────────────────── 留档


def log_dir(config: Config) -> Path:
    return Path(config.log_dir).expanduser() if config.log_dir else _DEFAULT_LOG_DIR


def _write_artifacts(request_id: str, config: Config, rgb, depth, target, box,
                     *, result: dict | None, detector, error: str | None = None) -> None:
    """每次请求留一份现场：请求参数 + 原始帧 + 结果/异常。失败不留空目录。"""
    if config.log_keep <= 0:
        return
    directory = log_dir(config) / request_id
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "request.json").write_text(json.dumps({
            "target": target,
            "box": box,
            "top_point_source": config.top_point_source,
            "frame_shape": {"rgb": list(rgb.shape), "depth": list(depth.shape)},
        }, ensure_ascii=False, indent=2))
        cv2.imwrite(str(directory / "rgb.jpg"), rgb)
        np.save(directory / "depth.npy", np.asarray(depth, dtype=np.uint16))
        if detector is not None and hasattr(detector, "diagnostics"):
            (directory / "detector.json").write_text(
                json.dumps(detector.diagnostics(), ensure_ascii=False, indent=2,
                           default=_json_default))
        if error is not None:
            (directory / "error.txt").write_text(error)
        (directory / "result.json").write_text(json.dumps(
            result, ensure_ascii=False, indent=2, default=_json_default))
    except Exception:                                # noqa: BLE001 —— 留档失败不阻断测量
        log.exception("写留档失败（不影响这一次结果）：%s", directory)
        return
    _prune_artifacts(log_dir(config), config.log_keep)


def _prune_artifacts(root: Path, keep: int) -> None:
    try:
        directories = sorted(
            (p for p in root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )
        for stale in directories[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)
    except OSError:
        pass


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def _fmt_point(point) -> str:
    try:
        return "%.4f,%.4f,%.4f" % tuple(float(v) for v in point[:3])
    except (TypeError, ValueError, IndexError):
        return str(point)


def main() -> int:
    service.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
