"""
Detector factory.

Reads MODEL_ARCH from settings, resolves the model file path (downloading
if necessary), and returns the corresponding detector instance.

This is called once per process at startup (e.g. once in batched_detector_worker).
Failures here are FATAL — if the configured model can't be loaded, the
application cannot do its job, so we log critically and re-raise to stop
startup rather than limping along with no detector.
"""

from loguru import logger

from src.core.config import ModelType, settings
from src.core.exceptions import ModelConfigError, ModelDownloadError, ModelResolutionError
from src.vision.base import BaseDetector
from src.vision.detectors.hf import HFTransformerDetector
from src.vision.detectors.openvino import OpenVinoDetector
from src.vision.detectors.ultralytics_yolo import UltralyticsDetector
from src.vision.detectors.ultralytics_yolo_onnx import UltralyticsONNXDetector
from src.vision.detectors.yolox import YOLOXDetector
from src.vision.model_resolver import resolve_model_path


# Registry: MODEL_ARCH value -> builder callable. Avoids if/elif chain drift
# and makes `SUPPORTED_ARCHS` introspectable for tests / /metrics.
# All builders share one signature: (model_path, conf, device, **kw)
# where kw carries iou_thres / nms_thres / class_agnostic.
def _build_yolox(model_path: str, conf: float, device: str, **kw) -> BaseDetector:
    return YOLOXDetector(
        model_path=model_path,
        conf_thresh=conf,
        nms_thresh=kw.get("nms_thres", 0.45),
        class_agnostic=kw.get("class_agnostic", True),
    )


def _build_hf(model_name: str, input_dim: tuple[int, int] | None = None):
    def _fn(model_path: str, conf: float, device: str, **kw) -> BaseDetector:
        from src.core.config import settings as _s

        dim = input_dim or (_s.HF_INPUT_SIZE, _s.HF_INPUT_SIZE)
        return HFTransformerDetector(
            model_path=model_path,
            model_name=model_name,
            input_dim=dim,
            conf_thresh=conf,
            device=device,
        )

    return _fn


DETECTOR_REGISTRY: dict[str, object] = {
    ModelType.YOLOX.value: _build_yolox,
    ModelType.DFINE.value: _build_hf("dfine"),
    ModelType.RFDETR.value: _build_hf("rfdetr"),
    ModelType.OPENVINO.value: lambda model_path, conf, device, **kw: OpenVinoDetector(
        model_path=model_path, conf_thresh=conf, device=device.upper()
    ),
    ModelType.ULTRALYTICS.value: lambda model_path, conf, device, **kw: UltralyticsDetector(
        model_path=model_path, conf_thresh=conf, device=device
    ),
    ModelType.YOLO_ONNX.value: lambda model_path, conf, device, **kw: UltralyticsONNXDetector(
        model_path=model_path, conf_thresh=conf, iou_thres=kw.get("iou_thres", 0.45), device=device
    ),
}

SUPPORTED_ARCHS: list[str] = sorted(DETECTOR_REGISTRY.keys())


def get_detector() -> BaseDetector:
    """
    Build and return the detector configured via settings.MODEL_ARCH.

    Returns:
        A BaseDetector subclass instance, ready for predict()/predict_batch()

    Raises:
        ModelConfigError: MODEL_ID/MODEL_ARCH settings are invalid or
            MODEL_ARCH is not a supported value
        ModelDownloadError: Model needed downloading and that failed
        ModelResolutionError: Model resolution failed for any other reason
    """
    arch = settings.MODEL_ARCH
    arch_key = arch.value if isinstance(arch, ModelType) else str(arch)
    conf = settings.CONF_THRESHOLD
    device = settings.DEVICE.value
    iou_thres = settings.IOU_THRES
    nms_thres = settings.NMS_THRESHOLD

    try:
        model_path = resolve_model_path()
        logger.info(f"Resolved model path: {model_path} (arch={arch_key})")
    except (ModelConfigError, ModelDownloadError, ModelResolutionError) as e:
        logger.critical(f"FATAL MODEL CONFIG ERROR: {e}")
        raise
    except Exception as e:
        logger.critical(f"FATAL: Unexpected error resolving model path: {e}")
        raise ModelResolutionError("Unexpected error during model resolution") from e

    builder = DETECTOR_REGISTRY.get(arch_key)
    if builder is None:
        raise ModelConfigError(
            f"Unknown or unsupported MODEL_ARCH: '{arch_key}'. Supported values: {SUPPORTED_ARCHS}",
            context={"model_arch": arch_key},
        )
    try:
        return builder(  # type: ignore[operator]
            model_path,
            conf,
            device,
            iou_thres=iou_thres,
            nms_thres=nms_thres,
            class_agnostic=settings.CLASS_AGNOSTIC,
        )
    except (ModelConfigError, ModelDownloadError, ModelResolutionError):
        raise
    except Exception as e:
        raise ModelConfigError(
            f"Failed to build detector for arch '{arch_key}': {e}",
            context={"model_arch": arch_key},
        ) from e
