---
title: Speech to Text Backend
sdk: docker
app_port: 7860
pinned: false
---

# Speech-to-Text – Backend

This is the backend of my Speech-to-Text application, developed using Python and FastAPI.

It handles audio processing, speech recognition, translation, and database operations. For speech recognition, the application uses Faster-Whisper. It also uses NLLB-200 for translating the generated transcript into the selected language.

The frontend communicates with the backend through REST APIs and WebSockets.

## Features

- Live audio transcription using WebSocket.
- Speech recognition using Faster-Whisper.
- Automatic language detection.
- Support for multilingual audio.
- Audio file transcription.
- Translation using the NLLB-200 model.
- Save and retrieve transcription records from MySQL.
- APIs for managing saved transcriptions.
- Dashboard statistics.

## Technologies Used

| Technology | Usage |
|---|---|
| Python | Backend development |
| FastAPI | API development |
| Faster-Whisper | Speech recognition |
| NLLB-200 | Text translation |
| MySQL | Storing transcription records |
| SQLAlchemy | Database operations |
| WebSocket | Live audio communication |
| Uvicorn | Running the application |

## Project Structure

```text
backend/
├── routers/
├── tests/
├── main.py
├── config.py
├── database.py
├── models.py
├── schemas.py
├── crud.py
├── audio_storage.py
├── whisper_service.py
├── translation_service.py
├── websocket_manager.py
├── requirements.txt
├── .env.example
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_BACKEND_REPOSITORY_URL
cd backend
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it using PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Configure the database

Create a MySQL database named:

```sql
CREATE DATABASE speech_to_text_db;
```

### 5. Configure environment variables

Create a `.env` file in the backend directory using `.env.example` as a reference.

Update the database username, password, and other settings according to your local setup.

Do not upload your actual `.env` file or database credentials to GitHub.

### 6. Start the backend server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The backend will be available at:

```text
http://localhost:8000
```

FastAPI documentation:

```text
http://localhost:8000/docs
```

## Speech Recognition

The application uses Faster-Whisper to convert spoken audio into text.

The model is configured to run locally, with the model size, device, and compute type controlled by the backend configuration.

The first run may take additional time because the required model files need to be downloaded.

## Translation

For translation, the backend uses Meta's NLLB-200 multilingual translation model.

When a user selects a target language in the frontend, the backend processes the transcript and returns the translated text.

The model runs locally, so a paid Google Cloud Translation API key is not required.

## Database

MySQL is used to store transcription records and related information.

The database name used in this project is:

```text
speech_to_text_db
```

Database connection details are managed through environment variables.

## Frontend Integration

The backend communicates with the React frontend using:

**REST APIs:** Used for transcription records, translation requests, and other data operations.

**WebSocket:** Used to send audio data and receive transcription results during live recording.

WebSocket endpoint:

```text
ws://localhost:8000/ws/transcribe
```

## Running the Application

Start the backend first:

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Then open another terminal and start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

## A Note About Accuracy

Transcription and translation quality can vary depending on audio clarity, background noise, accents, language combinations, and model limitations.

This project uses locally running open-source models for speech recognition and translation.
