import logging
import operator
import os
import threading
import json
import base64
from pathlib import Path
from string import ascii_uppercase
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, InputLayer, MaxPooling2D
    from tensorflow.keras.models import Sequential, model_from_json
except ImportError:
    from keras.layers import Conv2D, Dense, Dropout, Flatten, InputLayer, MaxPooling2D
    from keras.models import Sequential, model_from_json

try:
    from hunspell import HunSpell as NativeHunSpell
except ImportError:
    NativeHunSpell = None

try:
    from hunspell import Hunspell as CyHunspell
except ImportError:
    CyHunspell = None

try:
    import enchant
except ImportError:
    enchant = None


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "final_project"
INSTANCE_DIR = BASE_DIR / "instance"
BACKEND_STATIC_DIR = BASE_DIR / "static"
UI_DIST_DIR = PROJECT_DIR / "ui1" / "dist" / "ui"
MODEL_DIR = PROJECT_DIR / "Sign-Language-To-Text-Conversion" / "Models"
MIN_THRESHOLD = 70
STABILITY_COUNT_THRESHOLD = 25
PREDICTION_LOCK = threading.RLock()

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

LEGACY_MODEL_OBJECTS = {
    "Sequential": Sequential,
    "InputLayer": InputLayer,
    "Conv2D": Conv2D,
    "MaxPooling2D": MaxPooling2D,
    "Flatten": Flatten,
    "Dense": Dense,
    "Dropout": Dropout,
}

os.makedirs(INSTANCE_DIR, exist_ok=True)
os.makedirs(BACKEND_STATIC_DIR, exist_ok=True)

app = Flask(
    __name__,
    static_folder=str(UI_DIST_DIR),
    static_url_path="/",
    instance_path=str(INSTANCE_DIR),
)
CORS(app)

app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{INSTANCE_DIR / 'thinkspeakai.db'}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)

    def to_dict(self):
        return {"id": self.id, "username": self.username, "email": self.email}


with app.app_context():
    db.create_all()


class SpellSuggestionEngine:
    def __init__(self) -> None:
        self._engine: Optional[Any] = None
        self._engine_name = "disabled"
        self._load()

    def _load(self) -> None:
        if NativeHunSpell is not None:
            for aff_path, dic_path in self._dictionary_candidates():
                try:
                    self._engine = NativeHunSpell(str(dic_path), str(aff_path))
                    self._engine_name = "hunspell-native"
                    LOGGER.info("Loaded Hunspell dictionary from %s", dic_path)
                    return
                except Exception:
                    continue

            try:
                self._engine = NativeHunSpell("en_US")
                self._engine_name = "hunspell-native"
                LOGGER.info("Loaded Hunspell using en_US alias")
                return
            except Exception:
                pass

        if CyHunspell is not None:
            try:
                self._engine = CyHunspell("en_US")
                self._engine_name = "hunspell-cython"
                LOGGER.info("Loaded cyhunspell using en_US alias")
                return
            except Exception:
                pass

        if enchant is not None:
            try:
                self._engine = enchant.Dict("en_US")
                self._engine_name = "enchant-fallback"
                LOGGER.warning("Hunspell was not available. Using enchant as fallback for suggestions.")
                return
            except Exception:
                pass

        LOGGER.warning("No spell suggestion backend was loaded. Suggestions will be empty.")

    def _dictionary_candidates(self) -> List[Tuple[Path, Path]]:
        roots = [
            BASE_DIR,
            PROJECT_DIR,
            Path(os.environ.get("HUNSPELL_HOME", "")) if os.environ.get("HUNSPELL_HOME") else None,
            Path(r"C:\Program Files\Hunspell\share\hunspell"),
            Path(r"C:\Program Files (x86)\Hunspell\share\hunspell"),
            Path(r"C:\msys64\mingw64\share\hunspell"),
            Path(r"C:\msys64\ucrt64\share\hunspell"),
        ]

        candidates: List[Tuple[Path, Path]] = []
        for root in roots:
            if root is None:
                continue
            aff_path = root / "en_US.aff"
            dic_path = root / "en_US.dic"
            if aff_path.exists() and dic_path.exists():
                candidates.append((aff_path, dic_path))
        return candidates

    def suggest(self, word: str, limit: int = 3) -> List[str]:
        cleaned = word.strip()
        if not cleaned or self._engine is None:
            return []

        try:
            suggestions = self._engine.suggest(cleaned)
        except Exception:
            LOGGER.exception("Suggestion lookup failed")
            return []

        normalized: List[str] = []
        for suggestion in suggestions:
            item = suggestion.decode("utf-8") if isinstance(suggestion, bytes) else str(suggestion)
            item = item.upper()
            if item and item not in normalized:
                normalized.append(item)
            if len(normalized) >= limit:
                break
        return normalized


class SignLanguagePredictor:
    def __init__(self) -> None:
        self.spell_engine = SpellSuggestionEngine()
        self.loaded_model = self._load_model("model_new.json", "model_new.h5")
        self.loaded_model_dru = self._load_model("model-bw_dru.json", "model-bw_dru.h5")
        self.loaded_model_tkdi = self._load_model("model-bw_tkdi.json", "model-bw_tkdi.h5")
        self.loaded_model_smn = self._load_model("model-bw_smn.json", "model-bw_smn.h5")
        self.reset_state()

    def _sanitize_model_json(self, model_json: str) -> str:
        parsed = json.loads(model_json)
        layers = parsed.get("config", {}).get("layers", [])
        has_input_layer = any(layer.get("class_name") == "InputLayer" for layer in layers)
        if not has_input_layer and layers:
            first_config = layers[0].get("config", {})
            batch_input_shape = first_config.get("batch_input_shape")
            if batch_input_shape:
                input_layer = {
                    "class_name": "InputLayer",
                    "config": {
                        "batch_input_shape": batch_input_shape,
                        "dtype": first_config.get("dtype", "float32"),
                        "sparse": False,
                        "ragged": False,
                        "name": f"{first_config.get('name', 'input')}_input",
                    },
                }
                layers.insert(0, input_layer)
                has_input_layer = True
        for layer in layers:
            config = layer.get("config", {})
            if layer.get("class_name") != "InputLayer":
                if has_input_layer or layer is not layers[0]:
                    config.pop("batch_input_shape", None)
                config.pop("input_shape", None)
        return json.dumps(parsed)

    def _load_model(self, json_name: str, weights_name: str):
        model_json = (MODEL_DIR / json_name).read_text(encoding="utf-8")
        model = model_from_json(self._sanitize_model_json(model_json), custom_objects=LEGACY_MODEL_OBJECTS)
        model.load_weights(str(MODEL_DIR / weights_name))
        LOGGER.info("Loaded model %s", weights_name)
        return model

    def reset_state(self) -> None:
        self.ct = {"blank": 0, **{letter: 0 for letter in ascii_uppercase}}
        self.blank_flag = 0
        self.word = ""
        self.sentence = ""
        self.current_symbol = "Empty"

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Unable to decode uploaded image.")

        # Mirror the frame exactly like the old OpenCV desktop loop before cropping the ROI.
        flipped_frame = cv2.flip(frame, 1)

        x1 = int(0.5 * frame.shape[1])
        y1 = 10
        x2 = frame.shape[1] - 10
        y2 = int(0.5 * frame.shape[1])

        roi = flipped_frame[y1:y2, x1:x2]
        if roi.size == 0:
            raise ValueError("Computed ROI is empty.")

        # This now matches the old Application.py order: crop ROI, then grayscale, blur, threshold, resize.
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 2)
        th3 = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
        _, res = cv2.threshold(th3, MIN_THRESHOLD, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return cv2.resize(res, (128, 128))

    def preprocess_static_sign_image(self, image_bytes: bytes) -> np.ndarray:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode sign image.")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 2)
        th3 = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
        _, res = cv2.threshold(th3, MIN_THRESHOLD, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return cv2.resize(res, (128, 128))

    def _refine_prediction(
        self,
        base_prediction: List[Tuple[str, float]],
        result_dru: np.ndarray,
        result_tkdi: np.ndarray,
        result_smn: np.ndarray,
    ) -> str:
        current_symbol = base_prediction[0][0]

        # These second-stage classifiers are reused from the desktop app for the ambiguous groups.
        if current_symbol in {"D", "R", "U"}:
            dru_prediction = {
                "D": result_dru[0][0],
                "R": result_dru[0][1],
                "U": result_dru[0][2],
            }
            current_symbol = sorted(dru_prediction.items(), key=operator.itemgetter(1), reverse=True)[0][0]

        if current_symbol in {"D", "I", "K", "T"}:
            tkdi_prediction = {
                "D": result_tkdi[0][0],
                "I": result_tkdi[0][1],
                "K": result_tkdi[0][2],
                "T": result_tkdi[0][3],
            }
            current_symbol = sorted(tkdi_prediction.items(), key=operator.itemgetter(1), reverse=True)[0][0]

        if current_symbol in {"M", "N", "S"}:
            smn_prediction = {
                "M": result_smn[0][0],
                "N": result_smn[0][1],
                "S": result_smn[0][2],
            }
            smn_prediction = sorted(smn_prediction.items(), key=operator.itemgetter(1), reverse=True)
            if smn_prediction[0][0] == "S":
                current_symbol = smn_prediction[0][0]
            else:
                current_symbol = base_prediction[0][0]

        return current_symbol

    def _update_text_state(self, symbol: str) -> None:
        self.current_symbol = symbol

        # The counter thresholds and blank handling below are the original stability rules from Tkinter.
        if self.current_symbol == "blank":
            for letter in ascii_uppercase:
                self.ct[letter] = 0

        self.ct[self.current_symbol] += 1

        if self.ct[self.current_symbol] <= STABILITY_COUNT_THRESHOLD:
            return

        for letter in ascii_uppercase:
            if letter == self.current_symbol:
                continue

            difference = abs(self.ct[self.current_symbol] - self.ct[letter])
            if difference <= 20:
                self.ct["blank"] = 0
                for reset_letter in ascii_uppercase:
                    self.ct[reset_letter] = 0
                return

        self.ct["blank"] = 0
        for reset_letter in ascii_uppercase:
            self.ct[reset_letter] = 0

        if self.current_symbol == "blank":
            if self.blank_flag == 0:
                self.blank_flag = 1
                if self.word.strip():
                    if self.sentence:
                        self.sentence += " "
                    self.sentence += self.word.strip()
                self.word = ""
        else:
            if len(self.sentence) > 16:
                self.sentence = ""
            self.blank_flag = 0
            self.word += self.current_symbol

    def _response_payload(self) -> Dict[str, Any]:
        return {
            "symbol": self.current_symbol,
            "word": self.word,
            "sentence": self.sentence,
            "suggestions": self.spell_engine.suggest(self.word, limit=3),
        }

    def predict_from_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        processed = self.preprocess_image(image_bytes)
        current_symbol = self.predict_symbol_from_processed(processed)
        with PREDICTION_LOCK:
            self._update_text_state(current_symbol)
            payload = self._response_payload()
            success, encoded = cv2.imencode(".png", processed)
            if success:
                payload["processed_preview"] = base64.b64encode(encoded.tobytes()).decode("ascii")
            return payload

    def predict_symbol_from_processed(self, processed: np.ndarray) -> str:
        test_image = processed.reshape(1, 128, 128, 1)

        with PREDICTION_LOCK:
            # Models are loaded once at startup and reused for each request.
            result = self.loaded_model.predict(test_image, verbose=0)
            result_dru = self.loaded_model_dru.predict(test_image, verbose=0)
            result_tkdi = self.loaded_model_tkdi.predict(test_image, verbose=0)
            result_smn = self.loaded_model_smn.predict(test_image, verbose=0)

        prediction = {"blank": result[0][0]}
        for index, letter in enumerate(ascii_uppercase, start=1):
            prediction[letter] = result[0][index]

        base_prediction = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)
        return self._refine_prediction(base_prediction, result_dru, result_tkdi, result_smn)

    def predict_symbol_from_static_sign_bytes(self, image_bytes: bytes) -> str:
        processed = self.preprocess_static_sign_image(image_bytes)
        return self.predict_symbol_from_processed(processed)

    def apply_suggestion(self, suggestion: str) -> Dict[str, Any]:
        cleaned = suggestion.strip().upper()
        with PREDICTION_LOCK:
            if cleaned:
                if self.sentence:
                    self.sentence += " "
                self.sentence += cleaned
                self.word = ""
                self.blank_flag = 0
                self.ct = {"blank": 0, **{letter: 0 for letter in ascii_uppercase}}
            return self._response_payload()


predictor = SignLanguagePredictor()


@app.route("/api/health")
def health():
    return jsonify(
        {
            "message": "ThinkSpeakAI backend is running",
            "spell_engine": predictor.spell_engine._engine_name,
        }
    )


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not username or not email or not password:
        return jsonify({"error": "Username, email, and password are required."}), 400

    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters long."}), 400

    if User.query.filter((User.username == username) | (User.email == email)).first():
        return jsonify({"error": "A user with that username or email already exists."}), 400

    user = User(
        username=username,
        email=email,
        password_hash=generate_password_hash(password),
    )
    db.session.add(user)
    db.session.commit()
    return jsonify({"message": "User registered", "user": user.to_dict()}), 201


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    identifier = (data.get("identifier") or data.get("username") or data.get("email") or "").strip()
    password = data.get("password") or ""

    if not identifier or not password:
        return jsonify({"error": "Username or email and password are required."}), 400

    user = User.query.filter((User.username == identifier) | (User.email == identifier)).first()
    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({"error": "Invalid credentials."}), 401

    return jsonify({"message": "Login successful", "user": user.to_dict()}), 200


@app.route("/api/predict", methods=["POST"])
def predict() -> Any:
    image = request.files.get("image")
    if image is None or image.filename == "":
        return jsonify({"error": "Image file is required in form field 'image'."}), 400

    try:
        payload = predictor.predict_from_bytes(image.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        LOGGER.exception("Prediction failed")
        return jsonify({"error": "Prediction failed."}), 500

    return jsonify(payload)


@app.route("/api/suggestion", methods=["POST"])
def apply_suggestion() -> Any:
    data = request.get_json(silent=True) or {}
    suggestion = data.get("suggestion", "")
    payload = predictor.apply_suggestion(suggestion)
    return jsonify(payload)


@app.route("/api/reset", methods=["POST"])
def reset_state() -> Any:
    with PREDICTION_LOCK:
        predictor.reset_state()
        payload = predictor._response_payload()
    return jsonify(payload)


@app.route("/api/speech-to-sign/slides", methods=["POST"])
def save_speech_to_sign_slides() -> Any:
    files = request.files.getlist("images")
    indices = request.form.getlist("indices")

    if not files:
        return jsonify({"error": "At least one image file is required in form field 'images'."}), 400

    if len(indices) != len(files):
        return jsonify({"error": "Each uploaded image must include a matching occurrence index."}), 400

    for existing_file in BACKEND_STATIC_DIR.iterdir():
        if existing_file.is_file() and existing_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            existing_file.unlink()

    saved_files: List[str] = []
    for index_value, uploaded_file in zip(indices, files):
        try:
            occurrence = int(index_value)
        except ValueError:
            return jsonify({"error": f"Invalid occurrence index: {index_value}"}), 400

        if occurrence < 1:
            return jsonify({"error": "Occurrence index must be 1 or greater."}), 400

        image_bytes = uploaded_file.read()
        if not image_bytes:
            return jsonify({"error": f"Uploaded image for occurrence {occurrence} was empty."}), 400

        decoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(decoded, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": f"Uploaded image for occurrence {occurrence} could not be decoded."}), 400

        target_path = BACKEND_STATIC_DIR / f"{occurrence}.jpg"
        success = cv2.imwrite(str(target_path), image)
        if not success:
            return jsonify({"error": f"Failed to save image for occurrence {occurrence}."}), 500

        saved_files.append(target_path.name)

    return jsonify({"message": "Slideshow images saved.", "saved_files": sorted(saved_files, key=lambda name: int(Path(name).stem))})


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve(path):
    dist_dir = app.static_folder
    if not dist_dir:
        return jsonify({"error": "Frontend static folder not configured"}), 500

    file_path = os.path.join(dist_dir, path)
    if path and os.path.exists(file_path):
        return send_from_directory(dist_dir, path)

    index_path = os.path.join(dist_dir, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(dist_dir, "index.html")

    return jsonify({"error": "Frontend not built yet"}), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
