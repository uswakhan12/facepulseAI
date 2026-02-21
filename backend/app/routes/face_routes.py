"""Handle image uploads and face API calls."""

import asyncio
import sys
import base64
import json
import logging
import uuid
from pathlib import Path

import re

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect

from app.services.analytics import log_face_detection
from app.services.face_detection import detect_faces, detect_faces_from_bytes

try:
    from app.services.face_recognition import recognize_faces, validate_face_detectable
    FACE_RECOGNITION_AVAILABLE = True
    FACE_RECOGNITION_ERROR = None
except Exception as e:
    FACE_RECOGNITION_AVAILABLE = False
    FACE_RECOGNITION_ERROR = str(e)
    recognize_faces = None
    validate_face_detectable = None

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _validate_file_type(filename: str) -> None:
    """Validate that the uploaded file is an allowed image type."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )


def _sanitize_name(name: str) -> str:
    """Sanitize name for use as filename (alphanumeric, underscore, hyphen only)."""
    cleaned = re.sub(r"[^\w\s-]", "", name.strip())
    return re.sub(r"[-\s]+", "_", cleaned).lower() or "unknown"


@router.post("/register")
async def register_face_route(
    file: UploadFile = File(...),
    name: str = Form(...),
):
    """
    Register a face with a name. Saves the image to static/known_faces/{name}.ext.
    Use this image as reference when recognizing faces.
    """
    _validate_file_type(file.filename)
    if not name or not name.strip():
        raise HTTPException(status_code=400, detail="Name is required")

    safe_name = _sanitize_name(name)
    known_faces_dir = Path(__file__).parent.parent / "static" / "known_faces"
    known_faces_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower()
    out_path = known_faces_dir / f"{safe_name}{ext}"

    contents = await file.read()
    out_path.write_bytes(contents)

    # Validate that a face was detected so recognition will work
    if FACE_RECOGNITION_AVAILABLE and validate_face_detectable:
        valid = await asyncio.to_thread(validate_face_detectable, out_path)
        if not valid:
            out_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="No face detected in this image. Please use a clear, front-facing photo with good lighting.",
            )

    return {"message": f"Face registered as '{safe_name}'", "name": safe_name}


@router.get("/recognition-status")
async def recognition_status_route():
    """Check if face recognition is available and return any import error."""
    return {
        "available": FACE_RECOGNITION_AVAILABLE,
        "error": FACE_RECOGNITION_ERROR,
        "python_path": sys.executable,
    }


@router.get("/registered")
async def list_registered_route():
    """List names of registered faces."""
    known_faces_dir = Path(__file__).parent.parent / "static" / "known_faces"
    if not known_faces_dir.exists():
        return {"names": []}
    names = [
        p.stem
        for p in known_faces_dir.iterdir()
        if p.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    return {"names": sorted(names)}


@router.post("/detect_faces")
async def detect_faces_route(file: UploadFile = File(...)):
    """
    Accept image upload, detect faces, and return face count and coordinates.
    Allowed formats: .jpg, .jpeg, .png
    """
    _validate_file_type(file.filename)

    uploads_dir = Path(__file__).parent.parent / "static" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower()
    temp_filename = f"{uuid.uuid4()}{ext}"
    temp_path = uploads_dir / temp_filename

    try:
        contents = await file.read()
        temp_path.write_bytes(contents)

        result = await asyncio.to_thread(detect_faces, str(temp_path))
        log_face_detection(result["face_count"], filename=file.filename, source="upload")

        return {
            "filename": file.filename,
            "face_count": result["face_count"],
            "face_coordinates": result["face_coordinates"],
            "faces": result["face_coordinates"],
            "quality_summary": result.get("quality_summary", ""),
        }
    finally:
        if temp_path.exists():
            temp_path.unlink()


@router.websocket("/webcam")
async def webcam_websocket(websocket: WebSocket):
    """
    Real-time webcam streaming: client sends base64 image frames,
    server responds with face count and coordinates.
    Message format: {"frame": "base64..."} -> {"face_count": N, "face_coordinates": [...]}
    """
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                frame_b64 = msg.get("frame")
                if not frame_b64:
                    await websocket.send_json({"error": "Missing 'frame' field"})
                    continue
                image_bytes = base64.b64decode(frame_b64)
                result = await asyncio.to_thread(detect_faces_from_bytes, image_bytes)
                log_face_detection(result["face_count"], source="webcam")
                await websocket.send_json(result)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON"})
            except Exception as e:
                logger.exception("Webcam frame error")
                await websocket.send_json({"error": str(e), "face_count": 0, "face_coordinates": []})
    except WebSocketDisconnect:
        pass


@router.post("/recognize_faces")
async def recognize_faces_route(
    file: UploadFile = File(...),
    demographics: bool = Query(False, description="Include gender estimate"),
):
    """
    Accept image upload, detect faces, and recognize them against known faces
    in static/known_faces/. Each image filename (without extension) is the person's name.
    Requires face_recognition package (and CMake for dlib).
    """
    if not FACE_RECOGNITION_AVAILABLE:
        msg = "Face recognition is not available. Install face_recognition (requires CMake and dlib)."
        if FACE_RECOGNITION_ERROR:
            msg += f" Error: {FACE_RECOGNITION_ERROR}"
        raise HTTPException(status_code=503, detail=msg)

    _validate_file_type(file.filename)

    uploads_dir = Path(__file__).parent.parent / "static" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower()
    temp_filename = f"{uuid.uuid4()}{ext}"
    temp_path = uploads_dir / temp_filename

    try:
        contents = await file.read()
        temp_path.write_bytes(contents)

        results, quality_summary_str = await asyncio.to_thread(
            recognize_faces, str(temp_path), None, demographics
        )
        log_face_detection(len(results), filename=file.filename, source="upload")

        return {
            "filename": file.filename,
            "face_count": len(results),
            "faces": results,
            "quality_summary": quality_summary_str,
        }
    finally:
        if temp_path.exists():
            temp_path.unlink()
