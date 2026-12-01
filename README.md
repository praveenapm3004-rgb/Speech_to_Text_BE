# Speech-to-Text – Frontend

This is the frontend of my Speech-to-Text application, built with React and Vite.

The application allows users to record their voice, view the transcribed text, and translate it into a selected language. It also provides options to save transcripts, download them, and view previously saved recordings.

## Features

- Record speech directly from the browser.
- View transcription results in the Live Studio.
- Support for multilingual speech recognition.
- Display the original transcript.
- Select a language to translate the transcript.
- Automatically update the translation when the target language changes.
- Save and download transcripts.
- View saved recordings in the History section.
- Check transcription statistics on the Dashboard.

## Technologies Used

- React – Building the user interface.
- Vite – Frontend development and build tool.
- JavaScript – Application functionality.
- CSS / Tailwind CSS – Styling and responsive layout.
- Axios – Communicating with backend APIs.
- WebSocket – Sending audio data for live transcription.

## Project Structure

```text
frontend/
├── public/
├── src/
│   ├── api/
│   │   └── axios.js
│   ├── assets/
│   ├── components/
│   ├── hooks/
│   │   └── useRecording.js
│   ├── pages/
│   │   ├── Dashboard.jsx
│   │   ├── History.jsx
│   │   └── Studio.jsx
│   ├── utils/
│   ├── App.jsx
│   └── main.jsx
├── index.html
├── package.json
├── package-lock.json
└── vite.config.js
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_FRONTEND_REPOSITORY_URL
cd frontend
```

### 2. Install dependencies

```bash
npm install
```

### 3. Configure the backend

Make sure the backend server is running at:

```text
http://localhost:8000
```

The WebSocket connection used for live transcription is:

```text
ws://localhost:8000/ws/transcribe
```

If your local configuration uses environment variables for API URLs, configure them before starting the frontend.

### 4. Run the frontend

```bash
npm run dev
```

Open the application in your browser:

```text
http://localhost:5173
```

## Application Pages

**Dashboard**

Displays the total transcription count and provides an overview of saved activity.

**Live Studio**

This is the main recording area. Users can record speech, view the original transcription, choose a translation language, and save or download the results.

**History**

Displays previously saved transcription records so users can access their earlier work.

## Backend Connection

The frontend works with a FastAPI backend.

- WebSocket is used for live audio transcription.
- REST APIs are used for saving, retrieving, and managing transcription records.
- Translation requests are handled by the backend.

## Note

The backend must be running for recording, transcription, translation, and database-related features to work.

This frontend was developed as part of a Speech-to-Text application assignment.
