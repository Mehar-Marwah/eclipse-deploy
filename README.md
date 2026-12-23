# ECLIPSE Streamlit prototype

This is a separate browser-webcam version of ECLIPSE. It uses `streamlit-webrtc` to receive the visitor's camera stream, MediaPipe Face Landmarker to find a central facial region, and POS/CHROM projections to estimate a pulse-like rhythm from RGB changes.

## Files

```text
app.py
requirements.txt
face_landmarker.task
```

Copy the provided `face_landmarker.task` into this folder beside `app.py` before deploying.

## Deploy notes

For Streamlit Community Cloud, select Python 3.12 in Advanced settings when creating the app. The browser camera is accessed through WebRTC, not `cv2.VideoCapture(0)`. The code includes a public STUN server; some network routes may also need a TURN server for WebRTC to connect.

This is an experimental research demo, not a medical device or validated heart-rate monitor.
