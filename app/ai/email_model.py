"""Use the trained email classifier inside the app, with a safe fallback.

The model file is plain JSON (see ml/model.py). Before it is used, its SHA-256
is compared with the one recorded in metadata.json at training time, so a
corrupt or hand-edited file is rejected. If anything is wrong (file missing,
checksum mismatch, unreadable JSON, wrong format) the app quietly keeps using
the rule-based engine and /ai/status says why.

Settings (environment variables):
    EMAIL_MODEL      "on" (default) or "off"
    EMAIL_MODEL_DIR  folder with model.json and metadata.json
                     (default: models/email_status in the project)
"""

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from ml.model import EmailStatusModel

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "models" / "email_status"

# Probability needed to call the model's answer "high" or "medium" confidence.
HIGH = 0.75
MEDIUM = 0.5
# Below this the model is guessing, so the rule-based answer is used instead.
MINIMUM = 0.4


@dataclass(frozen=True)
class ModelState:
    active: bool
    version: str | None
    message: str
    model: EmailStatusModel | None = None


_lock = threading.Lock()
_cache: dict[tuple[str, str], ModelState] = {}


def _enabled() -> bool:
    value = os.getenv("EMAIL_MODEL", "on").strip().lower()
    return value not in {"off", "0", "false", "no"}


def _model_dir() -> Path:
    return Path(os.getenv("EMAIL_MODEL_DIR") or DEFAULT_DIR)


def _load(folder: Path) -> ModelState:
    model_path = folder / "model.json"
    meta_path = folder / "metadata.json"
    if not model_path.is_file() or not meta_path.is_file():
        return ModelState(False, None, "Model files not found, using the rules.")
    try:
        metadata = json.loads(meta_path.read_text("utf-8"))
        expected = metadata["model_file"]["sha256"]
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual != expected:
            return ModelState(
                False, None,
                "Model file does not match its recorded checksum, using the rules.",
            )
        model = EmailStatusModel.load(model_path)
        version = str(metadata.get("version"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return ModelState(
            False, None, f"Model could not be loaded ({error}), using the rules."
        )
    return ModelState(True, version, f"Trained email model {version} is active.", model)


def get_state() -> ModelState:
    """Current model state. The file is read once and then reused."""
    if not _enabled():
        return ModelState(
            False, None, "Trained email model is switched off (EMAIL_MODEL=off)."
        )
    folder = _model_dir()
    key = (str(folder), "on")
    with _lock:
        if key not in _cache:
            _cache[key] = _load(folder)
        return _cache[key]


def reset() -> None:
    """Forget the loaded model (used by tests)."""
    with _lock:
        _cache.clear()


def confidence_level(probability: float) -> str:
    if probability >= HIGH:
        return "high"
    if probability >= MEDIUM:
        return "medium"
    return "low"


def improve_analysis(text: str, rules_result: dict) -> dict:
    """Return rules_result with status and confidence decided by the model.

    Dates and summary always come from the rules. If the model is not active,
    or is unsure, rules_result is returned unchanged.
    """
    state = get_state()
    if not state.active or state.model is None:
        return rules_result

    prediction = state.model.predict(text)
    if prediction.known_terms == 0 or prediction.confidence < MINIMUM:
        return rules_result

    percent = round(prediction.confidence * 100)
    status = None if prediction.label == "Other" else prediction.label
    result = dict(rules_result)
    result["suggested_status"] = status
    result["confidence"] = confidence_level(prediction.confidence)
    reasons = [f"Trained model {state.version}: {prediction.label} ({percent}% sure)"]
    # Keywords found by the rules are only shown when they agree with the model.
    if rules_result.get("suggested_status") == status:
        reasons += list(rules_result.get("reasons", []))[:3]
    result["reasons"] = reasons
    return result
