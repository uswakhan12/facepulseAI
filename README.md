# FacePulseAI

Face detection and recognition app with FastAPI backend and React frontend. Register faces, detect/recognize from images or webcam, and optionally show gender (Male/Female) for frontal faces.

## Project Structure

```
facepulseai/
├── backend/           # FastAPI + face_recognition
│   ├── app/
│   │   ├── static/
│   │   │   └── known_faces/   # Register face images here (filename = name)
│   │   └── models/            # Gender Caffe models (prototxt; .caffemodel downloaded on first use)
│   └── venv/
├── frontend/          # React + Vite + shadcn-ui
├── .gitignore
└── README.md
```

## Run the Server

### Backend (port 8000)

```bash
cd backend
python -m venv venv
source venv/bin/activate   # or: .\venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Or use the run script (uses `./venv/bin/python`):

```bash
cd backend
./run.sh
```

**Note:** `face_recognition` requires CMake and dlib (`brew install cmake` on macOS). Gender model weights (~25MB) download automatically on first use.

### Frontend (port 8080)

```bash
cd frontend
npm install
npm run dev
```

## Verification

1. **Root endpoint:** http://localhost:8000/
   ```json
   {"message":"FacePulseAI API","status":"running"}
   ```

2. **Swagger UI:** http://localhost:8000/docs  
   - Test `/api/face/detect_faces` (POST)  
   - Upload an image and check the response

3. **Face detection test (curl):**
   ```bash
   curl -X POST "http://localhost:8000/api/face/detect_faces" \
     -F "file=@path/to/your/image.jpg"
   ```

4. **Expected JSON response (detect):**
   ```json
   {
     "filename": "photo.jpg",
     "face_count": 1,
     "face_coordinates": [{"x": 120, "y": 80, "width": 150, "height": 150, "blur_score": 85, "brightness": 90, "confidence": 0.95, "quality": "high"}],
     "quality_summary": "1 high-quality"
   }
   ```

5. **Recognize** (with `?demographics=true`) adds `name`, `gender` per face.

## Features

- **Face detection** – Upload image or use webcam; get face coordinates
- **Face recognition** – Register faces; recognize in uploads or webcam
- **Quality analysis** – Blur, brightness, confidence per face; summary like "3 high-quality, 2 low-quality"
- **Gender** – Optional Male/Female for frontal faces only (OpenCV DNN built-in; `pip install deepface` for higher accuracy)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API health check |
| `/api/face/detect_faces` | POST | Upload image, detect faces |
| `/api/face/recognize_faces` | POST | Upload image, recognize known faces. `?demographics=true` for gender |
| `/api/face/register` | POST | Register a face (Form: `file`, `name`) |
| `/api/face/webcam` | WebSocket | Real-time webcam: send `{"frame": "base64..."}`, receive face count & coords |
| `/docs` | GET | Swagger UI for testing |

## Webcam troubleshooting

If webcam fails to connect:

1. **Camera permission** – Allow camera access when the browser prompts.
2. **HTTPS** – On non-localhost, browsers require HTTPS for camera access.
3. **Backend running** – Ensure `uvicorn app.main:app --reload` is running on port 8000.
4. **WebSocket proxy** – If the proxy fails, set `VITE_WS_URL=ws://localhost:8000/api/face/webcam` in `.env` to connect directly.

## Dependencies (backend)

See `backend/requirements.txt`:

- **Server:** fastapi, uvicorn, python-multipart  
- **Face:** opencv-python, face_recognition (requires CMake + dlib)  
- **Image:** Pillow, numpy  
- **Optional:** `pip install deepface` for better gender accuracy (OpenCV DNN fallback built-in)
