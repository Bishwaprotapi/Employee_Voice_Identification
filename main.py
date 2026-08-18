"""Employee speaker identification API. Run: uvicorn main:app --reload"""
from __future__ import annotations
import io, logging, os, re, sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4
import numpy as np
import noisereduce as nr
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

logger = logging.getLogger("voice_id")

DATABASE_PATH = Path(os.getenv("VOICE_DATABASE_PATH", "voice_registry.db"))
RECORDINGS_DIRECTORY = Path(os.getenv("VOICE_RECORDINGS_DIRECTORY", "recordings"))
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(20 * 1024 * 1024)))
MODEL_SOURCE = os.getenv("SPEAKER_MODEL", "speechbrain/spkrec-ecapa-voxceleb")
MATCH_THRESHOLD = float(os.getenv("VOICE_MATCH_THRESHOLD", "0.48"))
STRONG_MATCH_THRESHOLD = float(os.getenv("STRONG_MATCH_THRESHOLD", "0.58"))
NOISE_REDUCTION_ENABLED = os.getenv("NOISE_REDUCTION_ENABLED", "true").lower() in {"1", "true", "yes"}
NOISE_REDUCTION_STRENGTH = float(os.getenv("NOISE_REDUCTION_STRENGTH", "0.65"))
MIN_SECONDS, MAX_SECONDS = float(os.getenv("MIN_VOICE_SECONDS", "0.40")), float(os.getenv("MAX_VOICE_SECONDS", "30"))
MIN_PROFILE_SPEECH_SECONDS = float(os.getenv("MIN_PROFILE_SPEECH_SECONDS", "2.0"))
MIN_IDENTIFICATION_SPEECH_SECONDS = float(os.getenv("MIN_IDENTIFICATION_SPEECH_SECONDS", "0.45"))
SHORT_VOICE_THRESHOLD = float(os.getenv("SHORT_VOICE_THRESHOLD", "0.48"))
SHORT_QUERY_MODEL_SECONDS = float(os.getenv("SHORT_QUERY_MODEL_SECONDS", "2.0"))
MIN_MATCH_MARGIN = float(os.getenv("MIN_MATCH_MARGIN", "0.06"))
REGISTRATION_OUTLIER_THRESHOLD = float(os.getenv("REGISTRATION_OUTLIER_THRESHOLD", "0.55"))
MIN_REGISTRATION_SAMPLES = 3
MAX_REGISTRATION_SAMPLES = 10
_model: EncoderClassifier | None = None
_model_lock = Lock()
_diarizer = None
_diarizer_lock = Lock()

def database() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database() -> None:
    with database() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS speaker_profiles (
          employee_id TEXT PRIMARY KEY, employee_name TEXT, embedding BLOB NOT NULL, embedding_dimension INTEGER NOT NULL,
          sample_count INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(speaker_profiles)").fetchall()}
        if "employee_name" not in columns:
            connection.execute("ALTER TABLE speaker_profiles ADD COLUMN employee_name TEXT")
        connection.execute("""CREATE TABLE IF NOT EXISTS voice_recordings (
          id TEXT PRIMARY KEY, employee_id TEXT, event_type TEXT NOT NULL, file_path TEXT NOT NULL,
          original_filename TEXT, content_type TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

def save_recording(audio: bytes, voice: UploadFile, event_type: str, employee_id: str | None = None) -> str:
    """Persist raw audio inside a separate folder for the employee."""
    if not employee_id:
        raise ValueError("A saved recording must have an employee ID")
    extension = Path(voice.filename or "").suffix.lower()
    if extension not in {".wav", ".mp3", ".m4a", ".flac", ".webm", ".ogg"}:
        extension = ".webm" if voice.content_type == "audio/webm" else ".audio"
    recording_id = str(uuid4())
    relative_path = Path(employee_id) / f"{event_type}-{recording_id}{extension}"
    target = RECORDINGS_DIRECTORY / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(audio)
    try:
        with database() as connection:
            connection.execute(
                "INSERT INTO voice_recordings(id, employee_id, event_type, file_path, original_filename, content_type) VALUES (?, ?, ?, ?, ?, ?)",
                (recording_id, employee_id, event_type, str(target), voice.filename, voice.content_type),
            )
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return recording_id

async def read_audio(voice: UploadFile) -> bytes:
    audio = await voice.read()
    logger.info("Received audio: filename=%s type=%s bytes=%d", voice.filename, voice.content_type, len(audio))
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"Audio file is too large; maximum is {MAX_AUDIO_BYTES // (1024 * 1024)} MB")
    return audio


def speaker_model() -> EncoderClassifier:
    global _model
    with _model_lock:
        if _model is None:
            _model = EncoderClassifier.from_hparams(
                source=MODEL_SOURCE,
                savedir="pretrained_models/ecapa-voxceleb",
                run_opts={"device": "cpu"},
                local_strategy=LocalStrategy.COPY,
            )
    return _model

def unit_vector(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32).reshape(-1); magnitude = np.linalg.norm(values)
    if magnitude == 0: raise ValueError("Could not make a voice embedding from this audio")
    return values / magnitude

def reduce_background_noise(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Apply moderate spectral-gating noise reduction without removing speaker characteristics."""
    if not NOISE_REDUCTION_ENABLED:
        return waveform
    try:
        cleaned = nr.reduce_noise(
            y=waveform.squeeze(0).cpu().numpy(), sr=sample_rate, stationary=False,
            prop_decrease=NOISE_REDUCTION_STRENGTH, n_fft=512, win_length=512, hop_length=160,
        )
        return torch.from_numpy(np.asarray(cleaned, dtype=np.float32)).unsqueeze(0)
    except Exception as error:
        logger.warning("Noise reduction skipped: %s", error)
        return waveform

def trim_silence(waveform: torch.Tensor, sample_rate: int, minimum_speech_seconds: float) -> torch.Tensor:
    """Energy-based VAD. Removes leading/trailing silence before embedding."""
    frame_size, hop_size = int(sample_rate * 0.03), int(sample_rate * 0.01)
    if waveform.shape[1] < frame_size:
        raise ValueError("Voice sample is too short")
    frames = waveform.unfold(1, frame_size, hop_size).squeeze(0)
    energy = torch.sqrt(torch.mean(frames.square(), dim=1) + 1e-10)
    # Relative threshold works consistently with different microphone gains.
    threshold = max(float(torch.quantile(energy, 0.95)) * 0.15, 0.004)
    active = torch.where(energy >= threshold)[0]
    if active.numel() == 0:
        raise ValueError("No clear speech was detected; record in a quieter place")
    padding = int(sample_rate * 0.20)
    start = max(0, int(active[0]) * hop_size - padding)
    end = min(waveform.shape[1], (int(active[-1]) * hop_size) + frame_size + padding)
    speech = waveform[:, start:end]
    if speech.shape[1] / sample_rate < minimum_speech_seconds:
        raise ValueError(f"At least {minimum_speech_seconds:g} seconds of speech is required")
    return speech

def create_embedding(
    audio_bytes: bytes,
    minimum_speech_seconds: float,
    model_minimum_seconds: float = 0,
    apply_noise_reduction: bool = True,
) -> tuple[np.ndarray, float]:
    try:
        samples, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(samples.T)
    except Exception as error:
        logger.warning("Audio decoder rejected input: %s", error)
        raise ValueError("Audio could not be decoded. Upload a valid WAV, MP3, M4A, FLAC, WebM, or OGG audio file.") from error
    if waveform.numel() == 0: raise ValueError("Audio file is empty")
    duration = waveform.shape[1] / sample_rate
    if not MIN_SECONDS <= duration <= MAX_SECONDS: raise ValueError(f"Voice sample must be between {MIN_SECONDS:g} and {MAX_SECONDS:g} seconds")
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000: waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    waveform = waveform / waveform.abs().max().clamp(min=1e-8)
    if apply_noise_reduction:
        waveform = reduce_background_noise(waveform, 16000)
    waveform = waveform / waveform.abs().max().clamp(min=1e-8)
    waveform = trim_silence(waveform, 16000, minimum_speech_seconds)
    speech_seconds = waveform.shape[1] / 16000
    # ECAPA works more consistently with at least a couple of seconds of frames.
    # Repeating a short query does not invent speech; it only prevents a too-short model input.
    model_waveform = waveform
    required_samples = int(model_minimum_seconds * 16000)
    if required_samples and model_waveform.shape[1] < required_samples:
        repetitions = (required_samples + model_waveform.shape[1] - 1) // model_waveform.shape[1]
        model_waveform = model_waveform.repeat(1, repetitions)[:, :required_samples]
    with torch.inference_mode(): embedding = speaker_model().encode_batch(model_waveform).squeeze().cpu().numpy()
    return unit_vector(embedding), speech_seconds

def diarization_waveform(audio_bytes: bytes) -> torch.Tensor:
    """Decode a full recording for diarization without storing it on disk."""
    try:
        samples, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except Exception as error:
        raise ValueError("Audio could not be decoded. Use WAV, MP3, M4A, FLAC, or OGG.") from error
    waveform = torch.from_numpy(samples.T).mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    return waveform / waveform.abs().max().clamp(min=1e-8)

def diarizer_pipeline():
    """Load the optional local multi-speaker diarization model once."""
    global _diarizer
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN after accepting the pyannote Community-1 model terms on Hugging Face")
    with _diarizer_lock:
        if _diarizer is None:
            try:
                from pyannote.audio import Pipeline
            except ImportError as error:
                raise RuntimeError("Multi-speaker support is not installed; run pip install -r requirements.txt") from error
            _diarizer = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=token)
            if _diarizer is None:
                raise RuntimeError("Could not load the pyannote diarization pipeline")
            _diarizer.to(torch.device("cpu"))
    return _diarizer

def save_profile(employee_id: str, embedding: np.ndarray) -> int:
    with database() as connection:
        current = connection.execute("SELECT embedding, embedding_dimension, sample_count FROM speaker_profiles WHERE employee_id=?", (employee_id,)).fetchone()
        if current:
            old = np.frombuffer(current["embedding"], dtype=np.float32, count=current["embedding_dimension"]); count = current["sample_count"]
            similarity = float(np.dot(old, embedding))
            if count >= 2 and similarity < REGISTRATION_OUTLIER_THRESHOLD:
                raise ValueError("This sample does not match the employee's registered voice; it was not saved")
            representative, sample_count = unit_vector((old * count) + embedding), count + 1
            connection.execute("UPDATE speaker_profiles SET embedding=?, embedding_dimension=?, sample_count=?, updated_at=CURRENT_TIMESTAMP WHERE employee_id=?", (representative.tobytes(), representative.size, sample_count, employee_id))
        else:
            representative, sample_count = embedding, 1
            connection.execute("INSERT INTO speaker_profiles(employee_id, embedding, embedding_dimension, sample_count) VALUES (?, ?, ?, ?)", (employee_id, representative.tobytes(), representative.size, sample_count))
    return sample_count

def create_profile(employee_id: str, employee_name: str | None, embeddings: list[np.ndarray]) -> int:
    """Create a new profile from 3–10 samples, using their normalized centroid."""
    representative = unit_vector(np.mean(np.stack(embeddings), axis=0))
    with database() as connection:
        existing = connection.execute("SELECT 1 FROM speaker_profiles WHERE employee_id=?", (employee_id,)).fetchone()
        if existing:
            raise FileExistsError("Employee is already registered; use the update endpoint to replace the voice profile")
        connection.execute(
            "INSERT INTO speaker_profiles(employee_id, employee_name, embedding, embedding_dimension, sample_count) VALUES (?, ?, ?, ?, ?)",
            (employee_id, employee_name, representative.tobytes(), representative.size, len(embeddings)),
        )
    return len(embeddings)

def profile_exists(employee_id: str) -> bool:
    with database() as connection:
        return connection.execute("SELECT 1 FROM speaker_profiles WHERE employee_id=?", (employee_id,)).fetchone() is not None

def replace_profile(employee_id: str, employee_name: str | None, embedding: np.ndarray, keep_recording_id: str) -> list[str]:
    """Replace profile and remove prior recording metadata, keeping the new recording."""
    with database() as connection:
        result = connection.execute(
            "UPDATE speaker_profiles SET employee_name=COALESCE(?, employee_name), embedding=?, embedding_dimension=?, sample_count=1, updated_at=CURRENT_TIMESTAMP WHERE employee_id=?",
            (employee_name, embedding.tobytes(), embedding.size, employee_id),
        )
        if result.rowcount == 0:
            raise LookupError("Employee voice profile was not found")
        rows = connection.execute(
            "SELECT file_path FROM voice_recordings WHERE employee_id=? AND id<>?",
            (employee_id, keep_recording_id),
        ).fetchall()
        connection.execute("DELETE FROM voice_recordings WHERE employee_id=? AND id<>?", (employee_id, keep_recording_id))
    return [row["file_path"] for row in rows]

def delete_profile(employee_id: str) -> list[str]:
    with database() as connection:
        result = connection.execute("DELETE FROM speaker_profiles WHERE employee_id=?", (employee_id,))
        if result.rowcount == 0:
            raise LookupError("Employee voice profile was not found")
        rows = connection.execute("SELECT file_path FROM voice_recordings WHERE employee_id=?", (employee_id,)).fetchall()
        connection.execute("DELETE FROM voice_recordings WHERE employee_id=?", (employee_id,))
    return [row["file_path"] for row in rows]

def remove_recording_files(paths: list[str]) -> None:
    for file_path in paths:
        target = Path(file_path)
        target.unlink(missing_ok=True)
        try:
            target.parent.rmdir()  # Removes the employee folder only when it is empty.
        except OSError:
            pass

def normalize_employee_id(employee_id: str) -> str:
    normalized = employee_id.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{0,63}", normalized):
        raise HTTPException(status_code=422, detail="employee_id may contain only letters, numbers, underscore, and hyphen")
    return normalized

@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database(); yield

app = FastAPI(title="Employee Voice Identification API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Local standalone test UI can call this API from any local port.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health() -> dict:
    try:
        with database() as connection: connection.execute("SELECT 1")
    except Exception as error:
        raise HTTPException(status_code=503, detail="SQLite database is unavailable") from error
    return {"status": "ok", "database": "sqlite", "threshold": MATCH_THRESHOLD}

async def register_from_uploads(employee_id: str, employee_name: str | None, uploads: list[UploadFile]) -> dict:
    """Create a new employee profile from 3 to 10 voice files in one request."""
    employee_id = normalize_employee_id(employee_id)
    employee_name = employee_name.strip() if employee_name else None
    if not employee_id: raise HTTPException(status_code=422, detail="employee_id cannot be empty")
    logger.info("Registration request: employee_id=%s samples=%d", employee_id, len(uploads))
    if not MIN_REGISTRATION_SAMPLES <= len(uploads) <= MAX_REGISTRATION_SAMPLES:
        logger.warning("Registration rejected: employee_id=%s needs 3-10 samples, received=%d", employee_id, len(uploads))
        raise HTTPException(status_code=422, detail=f"Registration requires {MIN_REGISTRATION_SAMPLES} to {MAX_REGISTRATION_SAMPLES} voice samples")
    audios = [await read_audio(upload) for upload in uploads]
    try:
        embeddings = [create_embedding(audio, MIN_PROFILE_SPEECH_SECONDS)[0] for audio in audios]
        sample_count = create_profile(employee_id, employee_name, embeddings)
    except ValueError as error:
        logger.warning("Registration rejected: employee_id=%s reason=%s", employee_id, error)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileExistsError as error: raise HTTPException(status_code=409, detail=str(error)) from error
    recording_ids = [save_recording(audio, upload, "registration", employee_id) for audio, upload in zip(audios, uploads)]
    return {"registered": True, "employee_id": employee_id, "employee_name": employee_name, "sample_count": sample_count, "recording_ids": recording_ids}

@app.post("/voice/register")
async def register_voice(
    employee_id: str = Form(...),
    employee_name: str | None = Form(None),
    voice: list[UploadFile] = File(..., description="Select 3 to 10 voice files"),
) -> dict:
    """Register with 3 to 10 voice files under the same `voice` form field."""
    return await register_from_uploads(employee_id, employee_name, voice)

@app.put("/voice/{employee_id}")
async def update_voice(employee_id: str, employee_name: str | None = Form(None), voice: UploadFile = File(...)) -> dict:
    """Replace an existing employee's saved voice profile with one new voice sample."""
    employee_id = normalize_employee_id(employee_id)
    employee_name = employee_name.strip() if employee_name else None
    if not employee_id: raise HTTPException(status_code=422, detail="employee_id cannot be empty")
    if not profile_exists(employee_id):
        raise HTTPException(status_code=404, detail="Employee voice profile was not found")
    audio = await read_audio(voice)
    try:
        embedding = create_embedding(audio, MIN_PROFILE_SPEECH_SECONDS)[0]
        # Save new recording first; the database update then retains only this recording.
        recording_id = save_recording(audio, voice, "replacement", employee_id)
        old_paths = replace_profile(employee_id, employee_name, embedding, recording_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    remove_recording_files(old_paths)
    return {"updated": True, "employee_id": employee_id, "sample_count": 1, "recording_id": recording_id}

@app.delete("/voice/{employee_id}")
def delete_voice(employee_id: str) -> dict:
    """Permanently delete one employee's saved embedding profile."""
    employee_id = normalize_employee_id(employee_id)
    if not employee_id: raise HTTPException(status_code=422, detail="employee_id cannot be empty")
    try:
        recording_paths = delete_profile(employee_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    remove_recording_files(recording_paths)
    return {"deleted": True, "employee_id": employee_id, "deleted_recording_count": len(recording_paths)}

def identify_single_from_audio(audio: bytes) -> dict:
    try:
        query, speech_seconds = create_embedding(audio, MIN_IDENTIFICATION_SPEECH_SECONDS, SHORT_QUERY_MODEL_SECONDS)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return match_employee(query, speech_seconds)

def match_employee(query: np.ndarray, speech_seconds: float) -> dict:
    with database() as connection: profiles = connection.execute("SELECT employee_id, employee_name, embedding, embedding_dimension FROM speaker_profiles").fetchall()
    if not profiles: raise HTTPException(status_code=404, detail="No employee voice profiles are registered")
    scores = [(row["employee_id"], row["employee_name"], float(np.dot(query, np.frombuffer(row["embedding"], dtype=np.float32, count=row["embedding_dimension"])))) for row in profiles if row["embedding_dimension"] == query.size]
    if not scores: raise HTTPException(status_code=500, detail="Registered embeddings are incompatible with the current model")
    scores.sort(key=lambda item: item[2], reverse=True)
    employee_id, employee_name, confidence = scores[0]
    runner_up_score = scores[1][2] if len(scores) > 1 else -1.0
    margin = confidence - runner_up_score
    threshold = SHORT_VOICE_THRESHOLD if speech_seconds < 2.0 else MATCH_THRESHOLD
    score_passes = confidence >= threshold
    strong_match = confidence >= STRONG_MATCH_THRESHOLD
    identified = score_passes and (margin >= MIN_MATCH_MARGIN or strong_match)
    reason = "strong_match" if strong_match else ("clear_margin" if identified else "close_to_another_profile")
    return {"identified": identified, "employee_id": employee_id if identified else None, "employee_name": employee_name if identified else None, "confidence": round(confidence, 4), "threshold": threshold, "margin": round(margin, 4), "speech_seconds": round(speech_seconds, 2), "reason": reason}

def identify_excerpt(
    waveform: torch.Tensor,
    start: float,
    end: float,
    speaker_label: str,
    apply_noise_reduction: bool = True,
) -> dict | None:
    """Identify one in-memory audio excerpt without saving the conversation."""
    start_sample, end_sample = int(start * 16000), min(int(end * 16000), waveform.shape[1])
    excerpt = waveform[:, start_sample:end_sample]
    if excerpt.numel() == 0:
        return None
    buffer = io.BytesIO()
    sf.write(buffer, excerpt.squeeze(0).cpu().numpy(), 16000, format="WAV", subtype="PCM_16")
    try:
        embedding, speech_seconds = create_embedding(
            buffer.getvalue(),
            MIN_IDENTIFICATION_SPEECH_SECONDS,
            SHORT_QUERY_MODEL_SECONDS,
            apply_noise_reduction=apply_noise_reduction,
        )
        match = match_employee(embedding, speech_seconds)
    except HTTPException as error:
        match = {"identified": False, "employee_id": None, "employee_name": None, "reason": error.detail}
    except ValueError as error:
        match = {"identified": False, "employee_id": None, "employee_name": None, "reason": str(error)}
    return {"speaker_label": speaker_label, "start_seconds": round(start, 2), "end_seconds": round(end, 2), **match}

def multi_speaker_result(segments: list[dict], method: str, include_unknown_speakers: bool = True) -> dict:
    counted_segments = segments if include_unknown_speakers else [segment for segment in segments if segment["identified"]]
    unique_speakers = []
    # A diarizer may assign more than one local label to the same person.  Once
    # an employee is confidently matched, consolidate by employee ID so every
    # conversation reports that employee only once.
    grouped_turns: dict[str, list[dict]] = {}
    for segment in counted_segments:
        key = f"EMPLOYEE_{segment['employee_id']}" if segment["identified"] else segment["speaker_label"]
        grouped_turns.setdefault(key, []).append(segment)
    for label, turns in sorted(grouped_turns.items()):
        best_turn = max(turns, key=lambda segment: segment.get("confidence", -1))
        unique_speakers.append({
            "speaker_label": label,
            "identified": best_turn["identified"],
            "employee_id": best_turn["employee_id"],
            "employee_name": best_turn["employee_name"],
            "confidence": best_turn.get("confidence"),
            "turn_count": len(turns),
        })
    return {
        "speaker_count": len(unique_speakers),
        "unidentified_segment_count": sum(1 for segment in segments if not segment["identified"]),
        "diarization_method": method,
        "unique_speakers": unique_speakers,
        "segments": segments,
    }

def fallback_multi_speaker_identification(waveform: torch.Tensor) -> dict:
    """Token-free fallback using denoised, overlapping conversation windows."""
    # Denoise the full conversation once.  Previously every overlapping window
    # ran spectral gating again, which made a batch of conversations extremely slow.
    waveform = reduce_background_noise(waveform, 16000)
    waveform = waveform / waveform.abs().max().clamp(min=1e-8)
    # Longer windows dramatically reduce encoder calls while still overlapping
    # enough to catch normal speaker changes in a conversation.
    window_seconds, hop_seconds = 3.0, 2.0
    total_seconds = waveform.shape[1] / 16000
    segments = []
    start = 0.0
    index = 1
    while start < total_seconds:
        end = min(start + window_seconds, total_seconds)
        if end - start >= MIN_IDENTIFICATION_SPEECH_SECONDS:
            segment = identify_excerpt(
                waveform,
                start,
                end,
                f"WINDOW_{index}",
                apply_noise_reduction=False,
            )
            if segment is not None:
                # Reuse the identified employee ID as a label so repeated windows consolidate.
                if segment["identified"]:
                    segment["speaker_label"] = f"EMPLOYEE_{segment['employee_id']}"
                segments.append(segment)
        start += hop_seconds
        index += 1
    # Fallback windows are analysis chunks, not diarized people.  They cannot
    # reliably split several unknown people, but an unmatched voice must still
    # be visible instead of being silently discarded from the response.
    for segment in segments:
        if not segment["identified"]:
            segment["speaker_label"] = "UNKNOWN_SPEAKER"
    return multi_speaker_result(segments, "local_window_fallback")

def identify_multiple_from_audio(audio: bytes, min_speakers: int, max_speakers: int | None) -> dict:
    """Diarize a multi-speaker recording, then identify each speaker turn."""
    if min_speakers < 2:
        raise HTTPException(status_code=422, detail="min_speakers must be at least 2 in multi-speaker mode")
    if max_speakers is not None and max_speakers < min_speakers:
        raise HTTPException(status_code=422, detail="max_speakers cannot be lower than min_speakers")
    try:
        waveform = diarization_waveform(audio)
        diarization_arguments = {"min_speakers": min_speakers}
        if max_speakers is not None:
            diarization_arguments["max_speakers"] = max_speakers
        diarization = diarizer_pipeline()({"waveform": waveform, "sample_rate": 16000}, **diarization_arguments)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        logger.warning("Pyannote diarization unavailable (%s); using local fallback", error)
        return fallback_multi_speaker_identification(waveform)
    except Exception as error:
        logger.warning("Pyannote diarization failed (%s); using local fallback", error)
        return fallback_multi_speaker_identification(waveform)

    segments = []
    for turn, speaker_label in diarization.speaker_diarization:
        start, end = float(turn.start), float(turn.end)
        if end - start < MIN_IDENTIFICATION_SPEECH_SECONDS:
            continue
        segment = identify_excerpt(waveform, start, end, str(speaker_label))
        if segment is not None:
            segments.append(segment)
    return multi_speaker_result(segments, "pyannote_community_1")

@app.post("/voice/identify")
async def identify_voice(
    voice: list[UploadFile] = File(..., description="Select one or more voice/conversation files"),
    multi_speaker: bool = Form(False),
    min_speakers: int = Form(2),
    max_speakers: int | None = Form(None),
) -> dict:
    """Identify one file, or automatically diarize a batch of conversations."""
    if not voice:
        raise HTTPException(status_code=422, detail="At least one voice file is required")
    if not multi_speaker and len(voice) == 1:
        return identify_single_from_audio(await read_audio(voice[0]))

    # A batch represents separate conversations.  Each conversation can contain
    # multiple people, so enable diarization automatically even if a client did
    # not send the optional multi_speaker field.
    conversation_mode = multi_speaker or len(voice) > 1
    conversations = []
    for index, upload in enumerate(voice, start=1):
        audio = await read_audio(upload)
        result = identify_multiple_from_audio(audio, min_speakers, max_speakers)
        conversations.append({"conversation_index": index, "filename": upload.filename, **result})

    common = {}
    for conversation in conversations:
        for speaker in conversation.get("unique_speakers", []):
            if not speaker["identified"]:
                continue
            employee_id = speaker["employee_id"]
            entry = common.setdefault(employee_id, {"employee_id": employee_id, "employee_name": speaker["employee_name"], "conversation_indexes": [], "conversation_filenames": []})
            entry["conversation_indexes"].append(conversation["conversation_index"])
            entry["conversation_filenames"].append(conversation["filename"])
    common_employees = [entry for entry in common.values() if len(entry["conversation_indexes"]) >= 2]
    return {
        "conversation_count": len(conversations),
        "multi_speaker": conversation_mode,
        "conversations": conversations,
        "common_employees": common_employees,
    }


def custom_openapi() -> dict:
    """Keep Swagger UI's multi-file picker working with its OpenAPI 3.1 renderer."""
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    for path in ("/voice/register", "/voice/identify"):
        request_schema = schema["paths"][path]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        component_name = request_schema.get("$ref", "").rsplit("/", 1)[-1]
        component = schema["components"]["schemas"].get(component_name, request_schema)
        voice_field = component.get("properties", {}).get("voice")
        if not voice_field:
            continue
        voice_items = voice_field.get("items", voice_field)
        # Swagger UI currently renders an OAS 3.1 contentMediaType array as text inputs.
        # Its supported `format: binary` representation renders a multi-file chooser.
        voice_items.pop("contentMediaType", None)
        voice_items["format"] = "binary"
    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi
