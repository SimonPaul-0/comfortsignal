from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent
if os.getenv("VERCEL"):
    # Vercel's deployment filesystem is read-only. /tmp is writable but ephemeral;
    # use a managed database/object store for durable production records.
    DATA = Path(tempfile.gettempdir()) / "comfortsignal"
else:
    DATA = Path(os.getenv("COMFORTSIGNAL_DATA_DIR", str(ROOT / "data")))
UPLOADS = DATA / "uploads"
DB_PATH = DATA / "comfort.db"
DATA.mkdir(parents=True, exist_ok=True)
UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="ComfortSignal", description="A simulated, non-diagnostic comfort monitoring prototype.")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS profiles (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            patient_name TEXT NOT NULL, age INTEGER, sex TEXT, blood_group TEXT,
            conditions TEXT, medications TEXT, allergies TEXT, notes TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS baselines (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            face_path TEXT, voice_path TEXT, saved_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS assessments (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            modality TEXT NOT NULL, result TEXT NOT NULL, confidence REAL NOT NULL,
            reason TEXT NOT NULL, symptoms TEXT NOT NULL, media_paths TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)


init_db()
ISO_NOW = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 180_000)
    return base64.b64encode(salt + digest).decode()


def verify_password(password: str, encoded: str) -> bool:
    raw = base64.b64decode(encoded)
    return hmac.compare_digest(hash_password(password, raw[:16]), encoded)


def current_user(authorization: Annotated[str | None, Header()] = None):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in to continue.")
    token = authorization[7:]
    with db() as conn:
        row = conn.execute("SELECT u.* FROM users u JOIN sessions s ON s.user_id=u.id WHERE s.token=?", (token,)).fetchone()
    if not row:
        raise HTTPException(401, "Your session expired. Please sign in again.")
    return row


def user_id(user=Depends(current_user)):
    return user["id"]


async def save_upload(upload: UploadFile, user: str, kind: str) -> tuple[Path, bytes]:
    raw = await upload.read()
    if not raw or len(raw) > 30 * 1024 * 1024:
        raise HTTPException(400, "File is empty or larger than the 30 MB limit.")
    suffix = Path(upload.filename or "upload").suffix.lower()
    allowed = {"image": {".jpg", ".jpeg", ".png", ".webp"}, "video": {".mp4", ".webm", ".mov"}, "audio": {".wav", ".mp3", ".m4a", ".webm", ".ogg"}}[kind]
    if suffix not in allowed:
        raise HTTPException(415, f"Unsupported {kind} file type.")
    path = UPLOADS / f"{user}_{uuid.uuid4().hex}{suffix}"
    path.write_bytes(raw)
    return path, raw


def validate_face(path: Path, kind: str) -> tuple[bool, str]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if kind == "image":
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return False, "We couldn't read this image. Try a clear JPG or PNG photo of one face."
        faces = cascade.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        return (len(faces) == 1, "" if len(faces) == 1 else ("We couldn't find a clear face. Try a brighter, front-facing photo." if len(faces) == 0 else "Please use an image with just one face."))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, "We couldn't read this video. Use a supported video with a visible face."
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    found = 0
    for i in range(min(12, total)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * max(1, total - 1) / max(1, min(12, total) - 1)))
        ok, frame = cap.read()
        if ok and len(cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(48, 48))) == 1:
            found += 1
    cap.release()
    return (found >= 1, "" if found else "No clear single face was found in the video. Try a short, well-lit, front-facing clip.")


def face_sample(path: Path, kind: str) -> np.ndarray | None:
    """Extract a normalized face crop for a simple, explicitly simulated comparison."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if kind == "image":
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        frames = [image] if image is not None else []
    else:
        cap = cv2.VideoCapture(str(path))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames = []
        for i in range(min(8, count)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * max(1, count - 1) / max(1, min(8, count) - 1)))
            ok, frame = cap.read()
            if ok: frames.append(frame)
        cap.release()
    samples = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
        if len(faces) == 1:
            x, y, w, h = faces[0]
            samples.append(cv2.resize(gray[y:y+h, x:x+w], (96, 96)).astype(np.float32) / 255.0)
    return np.mean(samples, axis=0) if samples else None


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/register")
def register(payload: dict):
    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))
    if len(name) < 2 or "@" not in email or len(password) < 8:
        raise HTTPException(400, "Enter your name, a valid email, and a password with at least 8 characters.")
    uid, token = str(uuid.uuid4()), secrets.token_urlsafe(32)
    try:
        with db() as conn:
            conn.execute("INSERT INTO users VALUES (?,?,?,?,?)", (uid, name, email, hash_password(password), ISO_NOW()))
            conn.execute("INSERT INTO profiles (user_id,patient_name,updated_at) VALUES (?,?,?)", (uid, name, ISO_NOW()))
            conn.execute("INSERT INTO sessions VALUES (?,?,?)", (token, uid, ISO_NOW()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists.")
    return {"token": token, "name": name, "email": email}


@app.post("/api/login")
def login(payload: dict):
    email, password = str(payload.get("email", "")).strip().lower(), str(payload.get("password", ""))
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            raise HTTPException(401, "Email or password is incorrect.")
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions VALUES (?,?,?)", (token, row["id"], ISO_NOW()))
    return {"token": token, "name": row["name"], "email": email}


@app.post("/api/logout")
def logout(authorization: Annotated[str | None, Header()] = None):
    if authorization and authorization.startswith("Bearer "):
        with db() as conn:
            conn.execute("DELETE FROM sessions WHERE token=?", (authorization[7:],))
    return {"ok": True}


@app.get("/api/me")
def me(user=Depends(current_user)):
    with db() as conn:
        p = conn.execute("SELECT * FROM profiles WHERE user_id=?", (user["id"],)).fetchone()
        b = conn.execute("SELECT face_path,voice_path,saved_at FROM baselines WHERE user_id=?", (user["id"],)).fetchone()
        history = conn.execute("SELECT id,modality,result,confidence,reason,symptoms,created_at FROM assessments WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (user["id"],)).fetchall()
    return {"name": user["name"], "email": user["email"], "profile": dict(p) if p else None,
            "baseline": {"face": bool(b and b["face_path"]), "voice": bool(b and b["voice_path"])} if b else {"face": False, "voice": False},
            "history": [dict(x) for x in history]}


@app.put("/api/profile")
def save_profile(payload: dict, uid=Depends(user_id)):
    name = str(payload.get("patient_name", "")).strip()
    if not name:
        raise HTTPException(400, "Patient name is required.")
    age = payload.get("age")
    if age not in (None, "") and (not str(age).isdigit() or not 0 <= int(age) <= 125):
        raise HTTPException(400, "Age must be between 0 and 125.")
    fields = [name, int(age) if age not in (None, "") else None, payload.get("sex", ""), payload.get("blood_group", ""), payload.get("conditions", ""), payload.get("medications", ""), payload.get("allergies", ""), payload.get("notes", ""), ISO_NOW(), uid]
    with db() as conn:
        conn.execute("UPDATE profiles SET patient_name=?,age=?,sex=?,blood_group=?,conditions=?,medications=?,allergies=?,notes=?,updated_at=? WHERE user_id=?", fields)
    return {"ok": True}


@app.post("/api/baseline/face")
async def baseline_face(file: UploadFile = File(...), uid=Depends(user_id)):
    kind = "video" if Path(file.filename or "").suffix.lower() in {".mp4", ".webm", ".mov"} else "image"
    path, _ = await save_upload(file, uid, kind)
    ok, reason = validate_face(path, kind)
    if not ok:
        path.unlink(missing_ok=True)
        raise HTTPException(422, reason)
    with db() as conn:
        conn.execute("INSERT INTO baselines (user_id,face_path,saved_at) VALUES (?,?,?) ON CONFLICT(user_id) DO UPDATE SET face_path=excluded.face_path,saved_at=excluded.saved_at", (uid, str(path), ISO_NOW()))
    return {"ok": True, "message": "Normal face baseline saved."}


@app.post("/api/baseline/voice")
async def baseline_voice(file: UploadFile = File(...), uid=Depends(user_id)):
    path, _ = await save_upload(file, uid, "audio")
    with db() as conn:
        conn.execute("INSERT INTO baselines (user_id,voice_path,saved_at) VALUES (?,?,?) ON CONFLICT(user_id) DO UPDATE SET voice_path=excluded.voice_path,saved_at=excluded.saved_at", (uid, str(path), ISO_NOW()))
    return {"ok": True, "message": "Normal voice baseline saved."}


@app.post("/api/assess")
async def assess(modality: str = Form(...), symptoms: str = Form("[]"), file: UploadFile = File(...), uid=Depends(user_id)):
    if modality not in {"photo", "video", "camera", "voice"}:
        raise HTTPException(400, "Choose photo, video, camera, or voice.")
    with db() as conn:
        baseline = conn.execute("SELECT * FROM baselines WHERE user_id=?", (uid,)).fetchone()
    if not baseline or not baseline["face_path"]:
        raise HTTPException(400, "Save a normal face baseline before starting an assessment.")
    kind = "audio" if modality == "voice" else ("video" if modality == "video" else "image")
    path, raw = await save_upload(file, uid, kind)
    if kind != "audio":
        ok, reason = validate_face(path, kind)
        if not ok:
            path.unlink(missing_ok=True)
            raise HTTPException(422, reason)
    elif not baseline["voice_path"]:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "Save a normal voice baseline before starting a voice check.")
    try:
        selected = json.loads(symptoms)
        if not isinstance(selected, list): selected = []
    except Exception:
        selected = []
    valid = {"body pain", "shoulder pain", "neck pain", "tiredness", "poor sleep", "headache", "feeling unsettled"}
    selected = [str(x) for x in selected if str(x) in valid]
    # This visual difference score is intentionally a demo signal, not a pain model.
    if kind != "audio":
        baseline_face = face_sample(Path(baseline["face_path"]), "video" if Path(baseline["face_path"]).suffix.lower() in {".mp4", ".webm", ".mov"} else "image")
        current_face = face_sample(path, kind)
        difference = float(np.mean(np.abs(current_face - baseline_face))) if current_face is not None and baseline_face is not None else 0.0
        seed = int(hashlib.sha256(raw + uid.encode()).hexdigest()[:8], 16)
        score = 0.18 + min(difference * 2.0, 0.48) + (seed % 9) / 100 + min(len(selected), 3) * 0.07
    else:
        # Voice input is retained for caregiver review; its level is simulated from the sample bytes.
        seed = int(hashlib.sha256(raw + uid.encode()).hexdigest()[:8], 16)
        score = 0.20 + (seed % 49) / 100 + min(len(selected), 3) * 0.07
    score = min(score, 0.94)
    if score >= 0.72: result = "pain"
    elif score >= 0.53: result = "fatigue"
    elif score >= 0.34: result = "possible discomfort"
    else: result = "no clear discomfort signal"
    reason = (f"Reported {', '.join(selected[:2])}; the simulated {modality} check marked {result}." if selected else f"The simulated {modality} check compared this input with the saved normal baseline; review the patient directly.")
    if result == "no clear discomfort signal": reason = "No clear discomfort signal in this simulated check; continue routine observation."
    assessment_id = str(uuid.uuid4())
    with db() as conn:
        conn.execute("INSERT INTO assessments VALUES (?,?,?,?,?,?,?,?,?)", (assessment_id, uid, modality, result, round(score, 2), reason, json.dumps(selected), json.dumps([str(path)]), ISO_NOW()))
    return {"id": assessment_id, "result": result, "confidence": round(score, 2), "reason": reason, "modality": modality, "created_at": ISO_NOW()}
