"""Local, commercial-clean background removal with BiRefNet (MIT) on onnxruntime.

``briaai/RMBG-2.0`` (CC BY-NC 4.0) is intentionally never used anywhere in this project.
Heavy imports (numpy, PIL, onnxruntime) are deferred so the MCP server starts fast.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trellis2_colab_mcp.errors import Trellis2Error
from trellis2_colab_mcp.logs import get_logger
from trellis2_colab_mcp.security import secure_mkdir, secure_write_bytes

log = get_logger("birefnet")

ENGINE = "birefnet-onnx"
INPUT_SIZE = 1024
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# A pixel counts as "transparent" below this alpha; an image is treated as already
# cut out when at least TRANSPARENT_MIN_RATIO of its pixels are transparent.
TRANSPARENT_ALPHA = 250
TRANSPARENT_MIN_RATIO = 0.01
FOREGROUND_ALPHA = 128
MIN_FOREGROUND_RATIO = 0.001


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str  # pinned commit -> reproducible + integrity checked below
    filename: str
    sha256: str
    size: int
    license: str = "MIT"


MODELS: dict[str, ModelSpec] = {
    "lite": ModelSpec(
        repo_id="onnx-community/BiRefNet_lite-ONNX",
        revision="de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        filename="onnx/model.onnx",
        sha256="5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        size=224_005_088,
    ),
    "general": ModelSpec(
        repo_id="onnx-community/BiRefNet-ONNX",
        revision="534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67",
        filename="onnx/model.onnx",
        sha256="58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c",
        size=972_666_916,
    ),
}


@dataclass(frozen=True)
class AlphaInfo:
    has_alpha_channel: bool
    transparent_ratio: float
    foreground_ratio: float

    @property
    def is_transparent(self) -> bool:
        return self.has_alpha_channel and self.transparent_ratio >= TRANSPARENT_MIN_RATIO


@dataclass(frozen=True)
class PrepareResult:
    prepared_path: Path
    was_already_transparent: bool
    width: int
    height: int
    foreground_ratio: float
    engine: str
    model: str | None
    elapsed_seconds: float


# ---------------------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------------------

def _open_image(path: Path):
    from PIL import Image, ImageOps

    try:
        img = Image.open(path)
        img.load()
    except Exception as exc:  # PIL raises many types for corrupt files
        raise Trellis2Error(
            "unreadable_image",
            f"Could not decode the image ({type(exc).__name__}).",
            "Check that the file is a valid PNG/JPEG/WebP image.",
        ) from exc
    # Respect EXIF orientation so the 3D model is not built from a rotated photo.
    return ImageOps.exif_transpose(img)


def analyze_alpha(img: Any) -> AlphaInfo:
    """Inspect transparency of a PIL image without modifying it."""
    import numpy as np

    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        return AlphaInfo(False, 0.0, 1.0)
    alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
    total = float(alpha.size) or 1.0
    return AlphaInfo(
        True,
        float((alpha < TRANSPARENT_ALPHA).sum()) / total,
        float((alpha >= FOREGROUND_ALPHA).sum()) / total,
    )


def default_prepared_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_rgba.png")


# ---------------------------------------------------------------------------------------
# Model download + inference
# ---------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class BiRefNetRemover:
    """Lazy-loading, thread-safe BiRefNet ONNX background remover."""

    def __init__(self, models_dir: Path, variant: str = "lite") -> None:
        if variant not in MODELS:
            raise ValueError(f"unknown BiRefNet variant {variant!r}")
        self.models_dir = models_dir
        self.variant = variant
        self.spec = MODELS[variant]
        self._session: Any = None
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return self.models_dir / f"birefnet-{self.variant}-{self.spec.sha256[:12]}.onnx"

    def ensure_model(self) -> Path:
        target = self.model_path
        if target.is_file() and target.stat().st_size == self.spec.size:
            return target
        secure_mkdir(self.models_dir)
        log.info("Downloading BiRefNet %s ONNX model (%d MB, one-time)...", self.variant, self.spec.size // 1_000_000)
        try:
            from huggingface_hub import hf_hub_download

            staging = self.models_dir / f".download-{os.getpid()}-{int(time.time())}"
            secure_mkdir(staging)
            try:
                downloaded = Path(
                    hf_hub_download(
                        repo_id=self.spec.repo_id,
                        filename=self.spec.filename,
                        revision=self.spec.revision,
                        local_dir=staging,
                        token=False,  # public MIT model; never send the user's token
                    )
                )
                digest = _sha256(downloaded)
                if digest != self.spec.sha256:
                    raise Trellis2Error(
                        "model_integrity_error",
                        "Downloaded BiRefNet model failed SHA-256 verification.",
                        "Retry later; if it persists, report it (upstream file may have changed).",
                    )
                os.chmod(downloaded, 0o600)
                os.replace(downloaded, target)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        except Trellis2Error:
            raise
        except Exception as exc:
            raise Trellis2Error(
                "model_download_failed",
                f"Could not download the BiRefNet ONNX model ({type(exc).__name__}).",
                "Check network access to huggingface.co and retry. The file is cached after the first success.",
            ) from exc
        return target

    def _get_session(self) -> Any:
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                ort.set_default_logger_severity(3)
                options = ort.SessionOptions()
                options.log_severity_level = 3
                self._session = ort.InferenceSession(
                    str(self.ensure_model()), sess_options=options, providers=["CPUExecutionProvider"]
                )
            return self._session

    def predict_mask(self, rgb_image: Any) -> Any:
        """Return an 8-bit (L mode) foreground mask with the image's original size."""
        import numpy as np
        from PIL import Image

        session = self._get_session()
        resized = rgb_image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
        tensor = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
        input_name = session.get_inputs()[0].name
        with self._lock:  # onnxruntime sessions are thread-safe, but keep CPU usage predictable
            outputs = session.run(None, {input_name: tensor})
        pred = np.asarray(outputs[-1], dtype=np.float32).squeeze()
        if pred.ndim != 2:
            pred = pred.reshape(pred.shape[-2], pred.shape[-1])
        pred = 1.0 / (1.0 + np.exp(-pred))  # model emits logits
        lo, hi = float(pred.min()), float(pred.max())
        if hi - lo > 1e-6:
            pred = (pred - lo) / (hi - lo)
        mask = Image.fromarray((np.clip(pred, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
        return mask.resize(rgb_image.size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------

MaskPredictor = Callable[[Any], Any]


def prepare_image(
    input_path: Path,
    output_path: Path,
    *,
    force: bool,
    predictor: MaskPredictor,
    model_label: str | None,
) -> PrepareResult:
    """Ensure an RGBA PNG with a real alpha cut-out exists at ``output_path``.

    Already transparent inputs are copied (re-encoded as PNG) unless ``force`` is set.
    """
    started = time.monotonic()
    if output_path.resolve() == input_path.resolve():
        raise Trellis2Error(
            "invalid_output_path",
            "output_path must differ from input_path (the original image is never overwritten).",
            "Omit output_path to get '<stem>_rgba.png' next to the input, or choose another file.",
        )
    img = _open_image(input_path)
    info = analyze_alpha(img)
    width, height = img.size

    if info.is_transparent and not force:
        rgba = img.convert("RGBA")
        foreground = info.foreground_ratio
        already = True
        engine, model = "passthrough", None
    else:
        rgb = img.convert("RGB")
        mask = predictor(rgb)
        rgba = rgb.copy()
        rgba.putalpha(mask)
        foreground = analyze_alpha(rgba).foreground_ratio
        already = info.is_transparent
        engine, model = ENGINE, model_label

    if foreground < MIN_FOREGROUND_RATIO:
        raise Trellis2Error(
            "no_foreground",
            "No foreground object was detected in the image (alpha is empty).",
            "Use an image with a clearly visible subject, or supply your own cut-out RGBA PNG.",
            details={"foreground_ratio": round(foreground, 5)},
        )

    import io

    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG", optimize=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replace; the user's output is a normal file, so relax to 0o644-ish via umask.
    secure_write_bytes(output_path, buffer.getvalue())
    try:
        os.chmod(output_path, 0o666 & ~_UMASK)
    except OSError:
        pass

    return PrepareResult(
        prepared_path=output_path,
        was_already_transparent=already,
        width=width,
        height=height,
        foreground_ratio=round(foreground, 4),
        engine=engine,
        model=model,
        elapsed_seconds=round(time.monotonic() - started, 2),
    )


def _read_umask() -> int:
    # Read once at import time (single-threaded) because os.umask is process-global.
    current = os.umask(0o022)
    os.umask(current)
    return current


_UMASK = _read_umask()
