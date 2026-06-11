from __future__ import annotations

import argparse
import cgi
import html
import json
import mimetypes
import sqlite3
import time
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import tensorflow as tf

from gradcam import generate_gradcam, overlay_heatmap
from preprocess import load_image, preprocess_for_prediction, resize_to_224
from utils import ensure_dir, load_config


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DB_PATH = Path("outputs/web_app/dr_vision_lab.db")


class PredictionStore:
    """SQLite storage for prediction history and app status."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_filename TEXT NOT NULL,
                    upload_path TEXT NOT NULL,
                    gradcam_path TEXT NOT NULL,
                    predicted_index INTEGER NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    image_size INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def insert(self, record: dict[str, object]) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    original_filename, upload_path, gradcam_path, predicted_index,
                    predicted_label, confidence, probabilities_json, model_path,
                    image_size, inference_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["original_filename"],
                    record["upload_path"],
                    record["gradcam_path"],
                    record["predicted_index"],
                    record["predicted_label"],
                    record["confidence"],
                    json.dumps(record["probabilities"]),
                    record["model_path"],
                    record["image_size"],
                    record["inference_ms"],
                    record["created_at"],
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def recent(self, limit: int = 12) -> list[dict[str, object]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def stats(self, class_names: list[str]) -> dict[str, object]:
        with self.connect() as connection:
            total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            average_confidence = connection.execute(
                "SELECT AVG(confidence) FROM predictions"
            ).fetchone()[0]
            rows = connection.execute(
                """
                SELECT predicted_index, COUNT(*) AS count
                FROM predictions
                GROUP BY predicted_index
                ORDER BY predicted_index
                """
            ).fetchall()

        counts = {str(index): 0 for index in range(len(class_names))}
        for row in rows:
            counts[str(row["predicted_index"])] = int(row["count"])

        return {
            "total_predictions": int(total),
            "average_confidence": float(average_confidence or 0.0),
            "class_counts": counts,
            "database_path": self.db_path.as_posix(),
        }

    def delete(self, prediction_id: int) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT upload_path, gradcam_path FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            if row is None:
                return False
            connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
            connection.commit()

        for key in ("upload_path", "gradcam_path"):
            path = Path(row[key])
            try:
                if path.exists() and path.is_file():
                    path.unlink()
            except OSError:
                pass
        return True

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, object]:
        probabilities = json.loads(row["probabilities_json"])
        upload_path = Path(row["upload_path"])
        gradcam_path = Path(row["gradcam_path"])
        return {
            "id": row["id"],
            "original_filename": row["original_filename"],
            "predicted_index": row["predicted_index"],
            "predicted_label": row["predicted_label"],
            "confidence": row["confidence"],
            "probabilities": probabilities,
            "model_path": row["model_path"],
            "image_size": row["image_size"],
            "inference_ms": row["inference_ms"],
            "created_at": row["created_at"],
            "upload_url": f"/file?path={upload_path.as_posix()}",
            "gradcam_url": f"/file?path={gradcam_path.as_posix()}",
        }


class DRWebApp:
    """Backend service for model inference, Grad-CAM, and SQLite persistence."""

    def __init__(self, config_path: str, model_path: str):
        self.config = load_config(config_path)
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}. Run training first.")

        self.image_size = int(self.config["training"]["image_size"])
        self.use_circular_crop = bool(self.config["training"]["use_circular_crop"])
        self.use_clahe = bool(self.config["training"]["use_clahe"])
        self.class_names = [
            self.config["classes"][index] for index in sorted(self.config["classes"])
        ]
        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        self.upload_dir = ensure_dir("outputs/web_app/uploads")
        self.result_dir = ensure_dir("outputs/web_app/results")
        self.store = PredictionStore(DB_PATH)

    def predict(self, image_path: Path, original_filename: str) -> dict[str, object]:
        started = time.perf_counter()
        preprocessed = preprocess_for_prediction(
            image_path,
            image_size=self.image_size,
            use_circular_crop=self.use_circular_crop,
            use_clahe=self.use_clahe,
        )
        image_batch = np.expand_dims(preprocessed, axis=0)
        probabilities = self.model.predict(image_batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))

        heatmap, _, _ = generate_gradcam(self.model, image_batch)
        original = resize_to_224(load_image(image_path), image_size=self.image_size)
        overlay = overlay_heatmap(original, heatmap)
        gradcam_path = self.result_dir / f"gradcam_{image_path.stem}.png"
        cv2.imwrite(str(gradcam_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        inference_ms = (time.perf_counter() - started) * 1000

        record = {
            "original_filename": original_filename,
            "upload_path": image_path.as_posix(),
            "gradcam_path": gradcam_path.as_posix(),
            "predicted_index": predicted_index,
            "predicted_label": self.class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "probabilities": [float(value) for value in probabilities],
            "model_path": self.model_path.as_posix(),
            "image_size": self.image_size,
            "inference_ms": inference_ms,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        prediction_id = self.store.insert(record)
        record["id"] = prediction_id
        record["upload_url"] = f"/file?path={image_path.as_posix()}"
        record["gradcam_url"] = f"/file?path={gradcam_path.as_posix()}"
        return record

    def status(self) -> dict[str, object]:
        stats = self.store.stats(self.class_names)
        return {
            "model_loaded": True,
            "model_name": self.model_path.name,
            "classes": self.class_names,
            "image_size": self.image_size,
            "database_connected": True,
            **stats,
        }


APP: DRWebApp | None = None


def render_app() -> bytes:
    assert APP is not None
    class_names_json = json.dumps(APP.class_names)
    html_document = HTML_TEMPLATE.replace("__CLASS_NAMES__", class_names_json)
    html_document = html_document.replace("__MODEL_NAME__", html.escape(APP.model_path.name))
    html_document = html_document.replace("__DB_PATH__", html.escape(DB_PATH.as_posix()))
    return html_document.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html(render_app())
            return
        if parsed.path == "/api/history":
            assert APP is not None
            self.send_json({"items": APP.store.recent(limit=24)})
            return
        if parsed.path == "/api/stats":
            assert APP is not None
            self.send_json(APP.status())
            return
        if parsed.path == "/file":
            query = parse_qs(parsed.query)
            self.send_file(Path(query.get("path", [""])[0]))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        assert APP is not None
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type"),
                },
            )
            field = form["image"]
            if isinstance(field, list):
                field = field[0]

            filename = Path(field.filename or "upload.jpg").name
            suffix = Path(filename).suffix.lower() or ".jpg"
            if suffix not in IMAGE_EXTENSIONS:
                raise ValueError("Please upload JPG, PNG, BMP, TIFF, or JPEG images only.")

            upload_path = APP.upload_dir / f"{uuid.uuid4().hex}{suffix}"
            with upload_path.open("wb") as file:
                file.write(field.file.read())

            prediction = APP.predict(upload_path, original_filename=filename)
            self.send_json({"prediction": prediction, "stats": APP.status()})
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/history":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        assert APP is not None
        query = parse_qs(parsed.query)
        try:
            prediction_id = int(query.get("id", ["0"])[0])
        except ValueError:
            self.send_json({"error": "Invalid prediction id."}, status=HTTPStatus.BAD_REQUEST)
            return

        deleted = APP.store.delete(prediction_id)
        if not deleted:
            self.send_json({"error": "Prediction not found."}, status=HTTPStatus.NOT_FOUND)
            return
        self.send_json({"deleted": True, "stats": APP.status()})

    def send_html(self, body: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, file_path: Path) -> None:
        allowed_roots = [
            Path("outputs/web_app/uploads").resolve(),
            Path("outputs/web_app/results").resolve(),
        ]
        resolved = file_path.resolve()
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not resolved.exists() or not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        data = resolved.read_bytes()
        content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DR Vision Lab</title>
  <style>
    :root {
      --ink: #111827;
      --muted: #64748b;
      --line: #dfe6ee;
      --panel: #ffffff;
      --panel-soft: #f8fafc;
      --nav: #07111d;
      --nav-2: #0d1b2a;
      --teal: #119e9a;
      --teal-dark: #087a78;
      --indigo: #3949ab;
      --violet: #7c3aed;
      --amber: #d97706;
      --red: #dc2626;
      --green: #16a34a;
      --shadow: 0 18px 50px rgba(15, 23, 42, 0.12);
      --radius: 8px;
    }
    * {
      box-sizing: border-box;
    }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background:
        linear-gradient(135deg, rgba(17, 158, 154, 0.08), transparent 34%),
        linear-gradient(180deg, #f8fafc 0%, #eef3f7 100%);
      color: var(--ink);
    }
    button, input {
      font: inherit;
    }
    button {
      cursor: pointer;
    }
    .shell {
      min-height: 100vh;
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
    }
    .sidebar {
      background: linear-gradient(180deg, var(--nav), var(--nav-2));
      color: #e5edf5;
      padding: 22px 18px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      padding-bottom: 18px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .brand-mark {
      width: 44px;
      height: 44px;
      display: grid;
      place-items: center;
      border-radius: var(--radius);
      border: 1px solid rgba(34, 211, 238, 0.5);
      color: #67e8f9;
      background: rgba(8, 122, 120, 0.18);
    }
    .brand h1 {
      margin: 0;
      font-size: 18px;
      letter-spacing: 0;
    }
    .brand p {
      margin: 2px 0 0;
      color: #9fb0c3;
      font-size: 12px;
    }
    .status-card, .about-card {
      border: 1px solid rgba(255, 255, 255, 0.12);
      background: rgba(255, 255, 255, 0.055);
      border-radius: var(--radius);
      padding: 15px;
    }
    .status-group + .status-group {
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid rgba(255, 255, 255, 0.09);
    }
    .status-title {
      margin: 0 0 8px;
      font-size: 12px;
      font-weight: 700;
      color: #f8fafc;
    }
    .status-line {
      display: flex;
      align-items: center;
      gap: 8px;
      color: #cbd5e1;
      font-size: 13px;
      line-height: 1.45;
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: var(--green);
      box-shadow: 0 0 0 4px rgba(22, 163, 74, 0.13);
      flex: 0 0 auto;
    }
    .nav {
      display: grid;
      gap: 8px;
    }
    .nav a {
      color: #dbe7f3;
      text-decoration: none;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px 13px;
      border-radius: var(--radius);
      font-size: 14px;
      font-weight: 700;
    }
    .nav a.active {
      background: linear-gradient(135deg, var(--teal), #20b7c6);
      color: white;
      box-shadow: 0 10px 26px rgba(17, 158, 154, 0.28);
    }
    .nav svg, .brand svg, .toolbar-button svg, .empty svg {
      width: 20px;
      height: 20px;
      stroke-width: 1.9;
    }
    .about-card {
      margin-top: auto;
      color: #d3deea;
      font-size: 13px;
      line-height: 1.55;
    }
    .about-card strong {
      display: block;
      color: white;
      margin-bottom: 7px;
      font-size: 13px;
    }
    .version {
      color: #7f91a7;
      font-size: 12px;
    }
    .main {
      padding: 26px;
      min-width: 0;
    }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 18px;
      margin-bottom: 18px;
    }
    .topbar h2 {
      margin: 0;
      font-size: 28px;
      line-height: 1.08;
      letter-spacing: 0;
    }
    .topbar p {
      margin: 8px 0 0;
      color: var(--muted);
      font-size: 14px;
    }
    .toolbar {
      display: flex;
      gap: 10px;
      align-items: center;
    }
    .toolbar-button {
      height: 40px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: var(--radius);
      border: 1px solid var(--line);
      background: white;
      color: #334155;
      padding: 0 12px;
      font-size: 13px;
      font-weight: 700;
    }
    .toolbar-button.primary {
      border-color: rgba(17, 158, 154, 0.45);
      color: var(--teal-dark);
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(310px, 0.9fr) minmax(330px, 1fr) minmax(330px, 1fr);
      gap: 16px;
      align-items: stretch;
    }
    .panel {
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .panel-header {
      padding: 15px 16px 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .panel-title {
      margin: 0;
      font-size: 14px;
      font-weight: 800;
    }
    .chip {
      border-radius: 999px;
      padding: 5px 10px;
      font-size: 11px;
      font-weight: 800;
      color: #166534;
      background: #dcfce7;
      white-space: nowrap;
    }
    .upload-panel {
      padding: 15px;
    }
    .dropzone {
      min-height: 205px;
      border: 1.5px dashed rgba(17, 158, 154, 0.65);
      border-radius: var(--radius);
      background: linear-gradient(180deg, #ffffff, #f8fbfc);
      display: grid;
      place-items: center;
      text-align: center;
      padding: 18px;
      transition: border-color 160ms ease, background 160ms ease, transform 160ms ease;
    }
    .dropzone.dragging {
      border-color: var(--teal-dark);
      background: #eefdfd;
      transform: translateY(-1px);
    }
    .upload-icon {
      width: 54px;
      height: 54px;
      border-radius: 999px;
      display: grid;
      place-items: center;
      margin: 0 auto 12px;
      color: var(--teal);
      background: #e7fbfa;
    }
    .dropzone strong {
      display: block;
      font-size: 14px;
      margin-bottom: 6px;
    }
    .dropzone span {
      color: var(--muted);
      font-size: 13px;
    }
    .file-input {
      display: none;
    }
    .choose-button, .predict-button {
      border: 0;
      border-radius: var(--radius);
      color: white;
      background: linear-gradient(135deg, var(--teal), var(--teal-dark));
      padding: 10px 15px;
      margin-top: 14px;
      font-weight: 800;
      font-size: 13px;
      box-shadow: 0 10px 24px rgba(17, 158, 154, 0.24);
    }
    .file-pill {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-top: 14px;
      padding: 11px;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: var(--panel-soft);
    }
    .thumb {
      width: 54px;
      height: 54px;
      border-radius: 7px;
      object-fit: cover;
      background: #e2e8f0;
    }
    .file-meta {
      min-width: 0;
      flex: 1;
    }
    .file-meta strong {
      display: block;
      font-size: 13px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .file-meta span {
      color: var(--muted);
      font-size: 12px;
    }
    .predict-button {
      width: 100%;
      height: 43px;
      margin-top: 14px;
    }
    .predict-button:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    .viewer {
      padding: 15px 16px 16px;
    }
    .image-stage {
      position: relative;
      aspect-ratio: 1.35;
      border-radius: var(--radius);
      background: #05070b;
      overflow: hidden;
      border: 1px solid #111827;
      display: grid;
      place-items: center;
    }
    .image-stage img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: none;
    }
    .image-stage.has-image img {
      display: block;
    }
    .empty {
      color: #94a3b8;
      display: grid;
      place-items: center;
      gap: 7px;
      font-size: 13px;
    }
    .image-stage.has-image .empty {
      display: none;
    }
    .result-grid {
      display: grid;
      grid-template-columns: minmax(380px, 1.4fr) minmax(270px, 0.8fr);
      gap: 16px;
      margin-top: 16px;
    }
    .result-body {
      padding: 16px;
      display: grid;
      grid-template-columns: 190px minmax(0, 1fr);
      gap: 20px;
      align-items: center;
    }
    .prediction-name {
      font-size: 30px;
      font-weight: 900;
      color: var(--teal-dark);
      line-height: 1;
      margin: 0 0 6px;
    }
    .prediction-subtitle {
      color: var(--muted);
      font-size: 13px;
      margin: 0;
    }
    .ring {
      width: 132px;
      height: 132px;
      border-radius: 999px;
      display: grid;
      place-items: center;
      margin-top: 18px;
      background: conic-gradient(var(--teal) var(--ring-value, 0deg), #e7edf3 0deg);
      position: relative;
    }
    .ring::after {
      content: "";
      width: 98px;
      height: 98px;
      border-radius: 999px;
      background: white;
      position: absolute;
    }
    .ring span {
      position: relative;
      z-index: 1;
      font-size: 22px;
      font-weight: 900;
    }
    .probabilities {
      display: grid;
      gap: 12px;
    }
    .prob-row {
      display: grid;
      grid-template-columns: 22px 112px minmax(80px, 1fr) 56px;
      gap: 10px;
      align-items: center;
      font-size: 13px;
    }
    .prob-index {
      color: var(--muted);
      font-weight: 800;
    }
    .prob-label {
      color: #334155;
      font-weight: 700;
    }
    .bar {
      height: 9px;
      border-radius: 999px;
      background: #e7edf3;
      overflow: hidden;
    }
    .bar div {
      height: 100%;
      width: 0%;
      border-radius: inherit;
      background: var(--teal);
      transition: width 450ms ease;
    }
    .prob-value {
      text-align: right;
      color: #334155;
      font-variant-numeric: tabular-nums;
      font-weight: 800;
    }
    .details {
      padding: 16px;
    }
    .detail-row {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      padding: 11px 0;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
    }
    .detail-row:last-child {
      border-bottom: 0;
    }
    .detail-row strong {
      color: #172033;
      text-align: right;
    }
    .history {
      margin-top: 16px;
    }
    .history-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 15px 16px;
      border-bottom: 1px solid var(--line);
    }
    .history-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    .history-table th {
      text-align: left;
      color: var(--muted);
      font-size: 12px;
      padding: 11px 16px;
      border-bottom: 1px solid var(--line);
      background: #fbfdff;
    }
    .history-table td {
      padding: 12px 16px;
      border-bottom: 1px solid #edf2f7;
      vertical-align: middle;
    }
    .history-image {
      width: 48px;
      height: 48px;
      object-fit: cover;
      border-radius: 7px;
      background: #e2e8f0;
      border: 1px solid #dbe3eb;
    }
    .class-cell strong {
      display: block;
      color: var(--teal-dark);
      margin-bottom: 2px;
    }
    .mini-bar {
      width: 120px;
      height: 7px;
      background: #e7edf3;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 5px;
    }
    .mini-bar div {
      height: 100%;
      background: var(--teal);
    }
    .prob-pills {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .prob-pill {
      border-radius: 7px;
      padding: 5px 8px;
      font-size: 12px;
      font-weight: 800;
      background: #eef8ff;
      color: #0369a1;
    }
    .table-actions {
      display: flex;
      gap: 8px;
    }
    .icon-button {
      width: 34px;
      height: 34px;
      border-radius: 7px;
      border: 1px solid var(--line);
      color: #334155;
      background: white;
      display: grid;
      place-items: center;
    }
    .icon-button.danger {
      color: var(--red);
    }
    .disclaimer {
      margin-top: 16px;
      border: 1px solid #f0c77a;
      background: #fff8ed;
      color: #713f12;
      border-radius: var(--radius);
      padding: 13px 15px;
      font-size: 13px;
      line-height: 1.45;
    }
    .toast {
      position: fixed;
      right: 24px;
      bottom: 24px;
      max-width: 360px;
      padding: 13px 15px;
      border-radius: var(--radius);
      background: #111827;
      color: white;
      box-shadow: var(--shadow);
      opacity: 0;
      transform: translateY(12px);
      pointer-events: none;
      transition: opacity 180ms ease, transform 180ms ease;
      font-size: 13px;
      z-index: 20;
    }
    .toast.show {
      opacity: 1;
      transform: translateY(0);
    }
    .hidden {
      display: none !important;
    }
    @media (max-width: 1180px) {
      .shell {
        grid-template-columns: 1fr;
      }
      .sidebar {
        position: static;
        display: grid;
        grid-template-columns: 1fr;
      }
      .about-card, .version {
        display: none;
      }
      .grid, .result-grid {
        grid-template-columns: 1fr;
      }
    }
    @media (max-width: 720px) {
      .main {
        padding: 18px 12px;
      }
      .topbar {
        display: block;
      }
      .toolbar {
        margin-top: 14px;
        flex-wrap: wrap;
      }
      .result-body {
        grid-template-columns: 1fr;
      }
      .prob-row {
        grid-template-columns: 18px 96px minmax(60px, 1fr) 52px;
      }
      .history-table {
        min-width: 840px;
      }
      .table-wrap {
        overflow-x: auto;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>
        </div>
        <div>
          <h1>DR Vision Lab</h1>
        </div>
      </div>
      <nav class="nav">
        <a class="active" href="#analyze"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>Analyze</a>
        <a href="#history"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>History</a>
        <a href="#metrics"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M4 19V9"/><path d="M10 19V5"/><path d="M16 19v-8"/><path d="M22 19H2"/></svg>Metrics</a>
      </nav>
      <div class="about-card">
        <strong>About This App</strong>
        Local AI screening dashboard for fundus-image DR stage classification with Grad-CAM review and SQLite prediction history.
      </div>
      <div class="version">DR Vision Lab v2.0.0</div>
    </aside>

    <main class="main">
      <section class="topbar" id="analyze">
        <div>
          <h2>Analyze Fundus Image</h2>
          <p>Local inference with model outputs, attention map, and persistent audit history.</p>
        </div>
        <div class="toolbar">
          <button class="toolbar-button" id="refreshButton" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v6h-6"/></svg>
            Refresh
          </button>
        </div>
      </section>

      <section class="grid">
        <div class="panel upload-panel">
          <div class="panel-header">
            <h3 class="panel-title">Upload Fundus Image</h3>
          </div>
          <form id="uploadForm">
            <label class="dropzone" id="dropzone" for="imageInput">
              <input class="file-input" id="imageInput" name="image" type="file" accept="image/*">
              <div>
                <div class="upload-icon">
                  <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M20 16.5A4.5 4.5 0 0 1 15.5 21h-7A4.5 4.5 0 0 1 4 16.5"/></svg>
                </div>
                <strong>Drop a retinal image</strong>
                <span>JPG, JPEG, PNG, BMP, TIFF</span>
                <br>
                <button class="choose-button" type="button" id="chooseButton">Choose Image</button>
              </div>
            </label>
            <div class="file-pill hidden" id="filePill">
              <img class="thumb" id="fileThumb" alt="">
              <div class="file-meta">
                <strong id="fileName"></strong>
                <span id="fileSize"></span>
              </div>
              <button class="icon-button" type="button" id="clearButton" aria-label="Clear selected image">×</button>
            </div>
            <button class="predict-button" id="predictButton" type="submit" disabled>Run Prediction</button>
          </form>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">Original Image</h3>
            <span class="chip">Input</span>
          </div>
          <div class="viewer">
            <div class="image-stage" id="inputStage">
              <img id="inputPreview" alt="Original fundus image">
              <div class="empty">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="m21 15-5-5L5 21"/><path d="M3 3v18h18"/><circle cx="9" cy="9" r="2"/></svg>
                Waiting for image
              </div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">Grad-CAM Overlay</h3>
            <span class="chip">Attention Map</span>
          </div>
          <div class="viewer">
            <div class="image-stage" id="gradcamStage">
              <img id="gradcamPreview" alt="Grad-CAM overlay">
              <div class="empty">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M4 14a8 8 0 0 1 16 0"/><path d="M12 14v7"/><path d="M8 21h8"/></svg>
                Ready after prediction
              </div>
            </div>
          </div>
        </div>
      </section>

      <section class="result-grid">
        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">Prediction Result</h3>
            <span class="chip" id="resultStatus">Idle</span>
          </div>
          <div class="result-body">
            <div>
              <p class="prediction-name" id="predictionName">No result</p>
              <p class="prediction-subtitle" id="predictionSubtitle">Upload an image to begin.</p>
              <div class="ring" id="confidenceRing" style="--ring-value: 0deg"><span id="confidenceText">0%</span></div>
            </div>
            <div class="probabilities" id="probabilities"></div>
          </div>
        </div>

        <div class="panel" id="metrics">
          <div class="panel-header">
            <h3 class="panel-title">Prediction Details</h3>
          </div>
          <div class="details">
            <div class="detail-row"><span>Predicted Class</span><strong id="detailClass">-</strong></div>
            <div class="detail-row"><span>Confidence Score</span><strong id="detailConfidence">-</strong></div>
            <div class="detail-row"><span>Inference Time</span><strong id="detailTime">-</strong></div>
            <div class="detail-row"><span>Total Predictions</span><strong id="detailTotal">0</strong></div>
            <div class="detail-row"><span>Average Confidence</span><strong id="detailAverage">0%</strong></div>
            <div class="detail-row"><span>Image Size</span><strong id="detailSize">224 x 224</strong></div>
          </div>
        </div>
      </section>

      <section class="panel history" id="history">
        <div class="history-header">
          <h3 class="panel-title">Recent Predictions</h3>
          <span class="chip">History</span>
        </div>
        <div class="table-wrap">
          <table class="history-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Image</th>
                <th>Predicted Class</th>
                <th>Confidence</th>
                <th>All Probabilities</th>
                <th>Date & Time</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody id="historyBody">
              <tr><td colspan="7">No predictions yet.</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <div class="disclaimer">
        <strong>Medical Disclaimer:</strong> This application is for educational and research purposes only and is not intended for clinical use. Always consult a qualified ophthalmologist for diagnosis and treatment.
      </div>
    </main>
  </div>
  <div class="toast" id="toast"></div>

  <script>
    const classNames = __CLASS_NAMES__;
    const classColors = ['#119e9a', '#2563eb', '#7c3aed', '#d97706', '#dc2626'];
    let selectedFile = null;

    const imageInput = document.getElementById('imageInput');
    const chooseButton = document.getElementById('chooseButton');
    const clearButton = document.getElementById('clearButton');
    const uploadForm = document.getElementById('uploadForm');
    const dropzone = document.getElementById('dropzone');
    const filePill = document.getElementById('filePill');
    const fileThumb = document.getElementById('fileThumb');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const predictButton = document.getElementById('predictButton');
    const inputStage = document.getElementById('inputStage');
    const inputPreview = document.getElementById('inputPreview');
    const gradcamStage = document.getElementById('gradcamStage');
    const gradcamPreview = document.getElementById('gradcamPreview');
    const probabilitiesEl = document.getElementById('probabilities');
    const historyBody = document.getElementById('historyBody');
    const toast = document.getElementById('toast');

    function percent(value) {
      return `${(value * 100).toFixed(2)}%`;
    }

    function formatBytes(bytes) {
      if (!bytes) return '0 B';
      const units = ['B', 'KB', 'MB', 'GB'];
      const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
      return `${(bytes / Math.pow(1024, index)).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
    }

    function showToast(message) {
      toast.textContent = message;
      toast.classList.add('show');
      window.setTimeout(() => toast.classList.remove('show'), 3200);
    }

    function setSelectedFile(file) {
      selectedFile = file;
      if (!file) {
        imageInput.value = '';
        filePill.classList.add('hidden');
        inputStage.classList.remove('has-image');
        inputPreview.removeAttribute('src');
        predictButton.disabled = true;
        return;
      }
      const url = URL.createObjectURL(file);
      fileThumb.src = url;
      inputPreview.src = url;
      fileName.textContent = file.name;
      fileSize.textContent = `${file.type || 'image'} • ${formatBytes(file.size)}`;
      filePill.classList.remove('hidden');
      inputStage.classList.add('has-image');
      gradcamStage.classList.remove('has-image');
      gradcamPreview.removeAttribute('src');
      predictButton.disabled = false;
      updateResult(null);
    }

    function initializeProbabilities() {
      probabilitiesEl.innerHTML = classNames.map((name, index) => `
        <div class="prob-row">
          <div class="prob-index">${index}</div>
          <div class="prob-label">${name}</div>
          <div class="bar"><div style="background:${classColors[index]}; width:0%"></div></div>
          <div class="prob-value">0%</div>
        </div>
      `).join('');
    }

    function updateResult(prediction) {
      if (!prediction) {
        document.getElementById('predictionName').textContent = 'No result';
        document.getElementById('predictionSubtitle').textContent = 'Upload an image to begin.';
        document.getElementById('confidenceRing').style.setProperty('--ring-value', '0deg');
        document.getElementById('confidenceText').textContent = '0%';
        document.getElementById('resultStatus').textContent = 'Idle';
        document.getElementById('detailClass').textContent = '-';
        document.getElementById('detailConfidence').textContent = '-';
        document.getElementById('detailTime').textContent = '-';
        initializeProbabilities();
        return;
      }

      const confidence = prediction.confidence || 0;
      document.getElementById('predictionName').textContent = prediction.predicted_label;
      document.getElementById('predictionSubtitle').textContent = `Class ${prediction.predicted_index} prediction`;
      document.getElementById('confidenceRing').style.setProperty('--ring-value', `${confidence * 360}deg`);
      document.getElementById('confidenceText').textContent = `${(confidence * 100).toFixed(1)}%`;
      document.getElementById('resultStatus').textContent = 'Completed';
      document.getElementById('detailClass').textContent = `${prediction.predicted_index} - ${prediction.predicted_label}`;
      document.getElementById('detailConfidence').textContent = percent(confidence);
      document.getElementById('detailTime').textContent = `${Math.round(prediction.inference_ms || 0)} ms`;
      document.getElementById('detailSize').textContent = `${prediction.image_size} x ${prediction.image_size}`;

      const bars = probabilitiesEl.querySelectorAll('.prob-row');
      prediction.probabilities.forEach((value, index) => {
        const row = bars[index];
        if (!row) return;
        row.querySelector('.bar div').style.width = `${value * 100}%`;
        row.querySelector('.prob-value').textContent = percent(value);
      });
      if (prediction.gradcam_url) {
        gradcamPreview.src = prediction.gradcam_url;
        gradcamStage.classList.add('has-image');
      }
    }

    async function loadStats() {
      const response = await fetch('/api/stats');
      const stats = await response.json();
      document.getElementById('detailTotal').textContent = stats.total_predictions;
      document.getElementById('detailAverage').textContent = percent(stats.average_confidence);
      return stats;
    }

    async function loadHistory() {
      const response = await fetch('/api/history');
      const data = await response.json();
      const items = data.items || [];
      if (!items.length) {
        historyBody.innerHTML = '<tr><td colspan="7">No predictions yet.</td></tr>';
        return;
      }
      historyBody.innerHTML = items.map(item => `
        <tr>
          <td>${item.id}</td>
          <td><img class="history-image" src="${item.upload_url}" alt=""></td>
          <td class="class-cell"><strong>${item.predicted_label}</strong><span>Class ${item.predicted_index}</span></td>
          <td>
            <strong>${percent(item.confidence)}</strong>
            <div class="mini-bar"><div style="width:${item.confidence * 100}%"></div></div>
          </td>
          <td>
            <div class="prob-pills">
              ${item.probabilities.map((value, index) => `<span class="prob-pill" style="color:${classColors[index]}">${percent(value)}</span>`).join('')}
            </div>
          </td>
          <td>${new Date(item.created_at).toLocaleString()}</td>
          <td>
            <div class="table-actions">
              <button class="icon-button" type="button" onclick="viewHistory(${item.id})" aria-label="View prediction">⌕</button>
              <button class="icon-button danger" type="button" onclick="deleteHistory(${item.id})" aria-label="Delete prediction">×</button>
            </div>
          </td>
        </tr>
      `).join('');
    }

    async function refreshAll() {
      const [stats] = await Promise.all([loadStats(), loadHistory()]);
      return stats;
    }

    async function handleRefresh(button) {
      const original = button.innerHTML;
      button.disabled = true;
      button.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v6h-6"/></svg>
        Refreshing
      `;
      try {
        const stats = await refreshAll();
        document.getElementById('resultStatus').textContent = 'Synced';
        showToast(`Dashboard refreshed • ${stats.total_predictions} saved prediction${stats.total_predictions === 1 ? '' : 's'}`);
      } catch (error) {
        showToast(`Refresh failed: ${error.message}`);
      } finally {
        button.disabled = false;
        button.innerHTML = original;
      }
    }

    window.viewHistory = async function(id) {
      const response = await fetch('/api/history');
      const data = await response.json();
      const item = (data.items || []).find(entry => entry.id === id);
      if (!item) return;
      inputPreview.src = item.upload_url;
      gradcamPreview.src = item.gradcam_url;
      inputStage.classList.add('has-image');
      gradcamStage.classList.add('has-image');
      updateResult(item);
      showToast(`Loaded prediction #${id}`);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    window.deleteHistory = async function(id) {
      const response = await fetch(`/api/history?id=${id}`, { method: 'DELETE' });
      const data = await response.json();
      if (!response.ok) {
        showToast(data.error || 'Delete failed');
        return;
      }
      await refreshAll();
      showToast(`Deleted prediction #${id}`);
    }

    chooseButton.addEventListener('click', () => imageInput.click());
    clearButton.addEventListener('click', () => setSelectedFile(null));
    imageInput.addEventListener('change', event => {
      const file = event.target.files && event.target.files[0];
      if (file) setSelectedFile(file);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
      dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.add('dragging');
      });
    });
    ['dragleave', 'drop'].forEach(eventName => {
      dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.remove('dragging');
      });
    });
    dropzone.addEventListener('drop', event => {
      const file = event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) setSelectedFile(file);
    });

    uploadForm.addEventListener('submit', async event => {
      event.preventDefault();
      if (!selectedFile) return;
      const formData = new FormData();
      formData.append('image', selectedFile);
      predictButton.disabled = true;
      predictButton.textContent = 'Analyzing...';
      document.getElementById('resultStatus').textContent = 'Running';
      try {
        const response = await fetch('/api/predict', { method: 'POST', body: formData });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Prediction failed');
        updateResult(data.prediction);
        await refreshAll();
        showToast('Prediction saved to SQLite history');
      } catch (error) {
        showToast(error.message);
        document.getElementById('resultStatus').textContent = 'Error';
      } finally {
        predictButton.disabled = false;
        predictButton.textContent = 'Run Prediction';
      }
    });

    document.getElementById('refreshButton').addEventListener('click', event => handleRefresh(event.currentTarget));
    initializeProbabilities();
    refreshAll();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DR Vision Lab localhost app.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default="models/dr_resnet50_best.keras")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    global APP
    APP = DRWebApp(config_path=args.config, model_path=args.model)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Open http://{args.host}:{args.port} in your browser")
    print(f"SQLite database: {DB_PATH}")
    print("Press Ctrl+C to stop the server")
    server.serve_forever()


if __name__ == "__main__":
    main()
