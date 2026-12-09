# ComfortSignal

A local, full stack demonstration for recording a patient's normal face and voice, saving basic care details, and creating simulated observations from a photo, video, webcam snapshot, or voice sample.

## Run locally

Use Python 3.10 or newer. On Windows, run `start.ps1` from PowerShell to create a virtual environment, install dependencies, and start the local app. Open the URL shown in the terminal: [http://127.0.0.1:8000](http://127.0.0.1:8000). Keep the terminal open while using the app.

Manual setup:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

The interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Deploying on Vercel

Vercel detects this root `main.py` FastAPI app and installs the packages from `requirements.txt`. Push these files, then redeploy the latest commit in Vercel. The app uses `/tmp/comfortsignal` on Vercel so startup does not try to write into the read-only deployment bundle.

**Vercel `/tmp` storage is temporary and isolated to a function instance.** The SQLite database and uploaded media may disappear between invocations, and separate instances will not share them. Use a hosted PostgreSQL database and persistent object storage before using Vercel for durable accounts, patient information, or media. The local SQLite setup is for local development and demo use only.

Create an account with name, email, and a password of at least eight characters. Email is used for sign-in; this local demo does not send email. Save patient details and a normal face baseline before a check. Save a normal voice recording as well before choosing voice. Browser camera and microphone access require localhost or HTTPS.

## What the simulation does

- OpenCV checks face photos and sampled video frames for exactly one detectable face. Non-face image/video inputs are rejected.
- A normalized face crop is compared to the saved face baseline to create a simple visual-difference demo score. Optional simple symptoms can influence the simulated output.
- Voice files are stored and paired with a required normal voice baseline. Voice scoring is deliberately synthetic; the prototype does not interpret speech or acoustics.
- Each check returns one label and a short explanation. The history, profile, baseline references, and uploaded media are stored locally in `data/comfort.db` and `data/uploads/`.

**This is a simulation, not a clinically validated model, diagnostic tool, or medical device.** Its result must not guide treatment or replace a caregiver's observation or professional medical advice. Keep the local data directory private; it contains sensitive health and media data.

## Stack

- FastAPI and SQLite
- OpenCV Haar cascade for face-presence validation
- Plain HTML, CSS, and JavaScript frontend
- Bearer-token sessions and PBKDF2 password hashing
