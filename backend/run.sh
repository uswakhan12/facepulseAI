#!/bin/bash
# Run the backend using this project's venv (with face_recognition installed)
cd "$(dirname "$0")"
./venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
