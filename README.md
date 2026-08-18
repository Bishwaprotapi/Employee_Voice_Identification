# Employee Voice Identification

FastAPI service that registers one speaker embedding per employee and later identifies the employee from only a voice file. New profiles require 3–10 samples. SQLite stores normalized speaker embeddings (`BLOB`) and metadata, while valid registration and replacement recordings are permanently saved under `recordings/`. Identification audio is never saved.

Accuracy tools included: ECAPA-TDNN pretrained speaker embedding, spectral-gating noise reduction, silence trimming (energy VAD), mono/16kHz normalisation, multi-sample embedding centroid, bad registration-sample rejection, and both a similarity threshold and a top-1 vs top-2 margin check.

## Setup
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```
The SpeechBrain ECAPA model downloads automatically on the first request, then remains cached in `pretrained_models/`.
On Windows the model files are copied from the Hugging Face cache instead of symlinked, so Administrator privileges and Developer Mode are not required.

No separate database server or password is needed. The `voice_registry.db` file and its tables are created automatically in this project folder when the API starts. Each employee has a dedicated audio folder: for example, EMP001 recordings are saved in `recordings/EMP001/`. Metadata is stored in the `voice_recordings` table. Updating an employee removes that employee's previous recordings and keeps the new recording. Deleting an employee removes that employee's profile and all recordings linked to that employee; the employee folder is removed when empty. Identification audio is processed only in memory and is not saved.

## Optional browser test app

`web_app/` is a standalone HTML/CSS/JS test client. It has no backend dependency: deleting the entire `web_app` folder later will not affect the FastAPI project. With the API running, open `web_app/index.html` in a browser, keep the default URL (`http://127.0.0.1:8000`), and select voice files to test each endpoint.

Each voice form also has a **Record microphone** button. For new registration, record 3–10 samples with at least 2 seconds of clear speech each. Allow browser microphone permission, then press **Stop recording**. Identification accepts approximately 1 second of clear speech (0.45 seconds after silence removal). Short queries are repeated only for model-frame stability; 2–3 seconds remains more reliable. The browser converts microphone recordings to WAV before sending them, which is the most reliable format for the API. Registration and replacement audio are permanently saved in `recordings/`; identification audio is not saved.

## Multiple-speaker identification

`POST /voice/identify` is the only identification endpoint. One file defaults to one speaker; send `multi_speaker=true` to separate speakers within that one conversation. Two or more uploaded files are always treated as separate multi-speaker conversations. `min_speakers=2` is used by default, while `max_speakers` is optional and has no limit by default. The API returns one consolidated result per detected employee, plus detailed speaker turns. This uses the local pyannote Community-1 diarization model. Before first use, accept its Hugging Face model terms, create a read token, and set it in the terminal:

The same `voice` field accepts multiple files. When two or more files are uploaded, each file is automatically treated as a separate multi-speaker conversation; no `multi_speaker` flag is required. The response includes `conversations` plus `common_employees`, listing every confirmed employee found in two or more conversations. For one conversation containing multiple people, send `multi_speaker=true`.

```powershell
$env:HF_TOKEN="your_hugging_face_read_token"
```

The first request downloads the model. Background noise reduction remains active for every identification segment. Overlapping speech (two people speaking at exactly the same time) cannot be reliably separated; use clear turns for the best results. Do not use diarization as a 100%-accurate security decision—keep a second factor for security-critical access.

When pyannote is unavailable, the API uses its token-free local-window fallback. In this mode, `speaker_count` counts only confirmed, unique employee IDs; `unidentified_segment_count` reports analysis windows that could not be confidently matched.

## API
Register a new employee with an optional `employee_name` and 3–10 clean samples in one request. The API averages them into one representative embedding. Identification returns the employee ID and the saved name when available.
```powershell
curl.exe -X POST http://127.0.0.1:8000/voice/register -F "employee_id=EMP001" -F "voice=@sample1.wav" -F "voice=@sample2.wav" -F "voice=@sample3.wav"
curl.exe -X POST http://127.0.0.1:8000/voice/identify -F "voice=@unknown.wav"
```
Response: `{"identified": true, "employee_id": "EMP001", "confidence": 0.91, "threshold": 0.78, "margin": 0.21}`

Replace an existing employee's profile (the new sample becomes sample 1):
```powershell
curl.exe -X PUT http://127.0.0.1:8000/voice/EMP001 -F "voice=@replacement.wav"
```

Delete an employee's embedding permanently:
```powershell
curl.exe -X DELETE http://127.0.0.1:8000/voice/EMP001
```

Set `VOICE_MATCH_THRESHOLD` (default `0.48`) and `MIN_MATCH_MARGIN` (default `0.06`) based on real recordings. `STRONG_MATCH_THRESHOLD` (default `0.58`) accepts a high-confidence match even when a duplicate or near-identical employee profile makes the margin small. Noise removal is enabled by default and can be configured using `NOISE_REDUCTION_ENABLED` and `NOISE_REDUCTION_STRENGTH` (default `0.65`).

WAV is the most reliable input, but WhatsApp OGG voice notes are also supported. Use 3–10 seconds of a single person speaking with low background noise. This is not security-grade voice authentication: add liveness/anti-spoofing and a second factor for high-security use.
