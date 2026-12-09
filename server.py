import csv
import io
import logging
import os
import time
import wave
from collections import deque
from datetime import datetime

import numpy as np
import librosa
import tensorflow as tf
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

FOLDER = os.path.dirname(os.path.abspath(__file__))

SAMPLE_RATE = 22050
DURATION = 3.0
N_MELS = 128
MAX_LEN = 216

SIMPAN_REKAMAN = True
NAMA_FILE_REKAMAN = os.path.join(FOLDER, "rekaman_terakhir.wav")

SIMPAN_CSV = True
NAMA_FILE_CSV = os.path.join(FOLDER, "riwayat_emosi.csv")
URUTAN_LABEL = ["marah", "senang", "netral", "sedih"]

FILE_DASHBOARD = os.path.join(FOLDER, "dashboard.html")

TERJEMAHAN = {
    "neutral": "netral",
    "happy": "senang",
    "sad": "sedih",
    "angry": "marah",
}

RIWAYAT = deque(maxlen=50)

PERINTAH = {"aktif": False, "diubah": 0.0}
ALAT = {"poll_terakhir": 0.0, "merekam": False}
BATAS_PERINTAH_DETIK = 4.0
BATAS_ALAT_TERHUBUNG_DETIK = 3.0


class SaringLogRutin(logging.Filter):
    def filter(self, record):
        pesan = record.getMessage()
        return "/perintah" not in pesan and "/hasil" not in pesan


logging.getLogger("uvicorn.access").addFilter(SaringLogRutin())

print("Memuat model, mohon tunggu...")
model = tf.keras.models.load_model(os.path.join(FOLDER, "emotion_model.keras"))
labels = np.load(os.path.join(FOLDER, "emotion_labels.npy"), allow_pickle=True)
mean, std = np.load(os.path.join(FOLDER, "emotion_norm.npy"))
print("Model siap. Label:", list(labels))

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def baca_wav(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as w:
        sr = w.getframerate()
        jumlah_kanal = w.getnchannels()
        lebar = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if lebar != 2:
        raise ValueError("WAV harus 16-bit")
    y = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if jumlah_kanal > 1:
        y = y.reshape(-1, jumlah_kanal).mean(axis=1)
    return y, sr


def preprocess_audio(y, sr):
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)

    y, _ = librosa.effects.trim(y, top_db=25)

    target_length = int(SAMPLE_RATE * DURATION)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=2048,
        hop_length=512,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < MAX_LEN:
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, MAX_LEN - mel_db.shape[1])),
            mode="constant",
            constant_values=mel_db.min(),
        )
    mel_db = mel_db[:, :MAX_LEN]

    mel_db = (mel_db - mean) / std
    return mel_db[np.newaxis, ..., np.newaxis].astype(np.float32)


def prediksi_emosi(y, sr):
    fitur = preprocess_audio(y, sr)
    prob = model.predict(fitur, verbose=0)[0]
    indeks = int(np.argmax(prob))
    emosi = str(labels[indeks])

    return {
        "emosi": TERJEMAHAN.get(emosi, emosi),
        "emosi_asli": emosi,
        "skor": round(float(prob[indeks]) * 100, 2),
        "probabilitas": {
            TERJEMAHAN.get(str(l), str(l)): round(float(p) * 100, 2)
            for l, p in zip(labels, prob)
        },
    }


def catat_csv(hasil):
    baru = not os.path.exists(NAMA_FILE_CSV)
    with open(NAMA_FILE_CSV, "a", newline="", encoding="utf-8") as f:
        penulis = csv.writer(f)
        if baru:
            penulis.writerow(["waktu", "emosi", "skor"] + URUTAN_LABEL + ["level_puncak"])
        penulis.writerow(
            [hasil["waktu"], hasil["emosi"], hasil["skor"]]
            + [hasil["probabilitas"].get(l, 0) for l in URUTAN_LABEL]
            + [hasil["level_puncak"]]
        )


@app.get("/", include_in_schema=False)
def beranda():
    return RedirectResponse("/dashboard")


@app.get("/status")
def cek():
    return {
        "status": "server aktif",
        "label": [str(l) for l in labels],
        "dashboard": "/dashboard",
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    if not os.path.exists(FILE_DASHBOARD):
        return HTMLResponse(
            "<h3>dashboard.html tidak ditemukan.</h3>"
            "<p>Simpan file dashboard.html di folder yang sama dengan server.py "
            "lalu muat ulang halaman ini.</p>",
            status_code=404,
        )
    with open(FILE_DASHBOARD, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


def perintah_aktif():
    if not PERINTAH["aktif"]:
        return False
    return (time.time() - PERINTAH["diubah"]) < BATAS_PERINTAH_DETIK


@app.post("/rekam/mulai")
def rekam_mulai():
    PERINTAH["aktif"] = True
    PERINTAH["diubah"] = time.time()
    return {"rekam": True}


@app.post("/rekam/selesai")
def rekam_selesai():
    PERINTAH["aktif"] = False
    PERINTAH["diubah"] = time.time()
    return {"rekam": False}


@app.get("/perintah")
def perintah(merekam: int = 0):
    ALAT["poll_terakhir"] = time.time()
    ALAT["merekam"] = bool(merekam)
    return {"rekam": perintah_aktif()}


@app.get("/hasil")
def ambil_hasil():
    sekarang = time.time()
    riwayat = []
    for r in RIWAYAT:
        item = dict(r)
        item["umur_detik"] = round(sekarang - item.pop("epoch"), 1)
        riwayat.append(item)

    terhubung = (
        ALAT["poll_terakhir"] > 0
        and (sekarang - ALAT["poll_terakhir"]) < BATAS_ALAT_TERHUBUNG_DETIK
    )
    return {
        "terakhir": riwayat[-1] if riwayat else None,
        "riwayat": riwayat,
        "alat": {
            "terhubung": terhubung,
            "merekam": bool(terhubung and ALAT["merekam"]),
            "ditahan": perintah_aktif(),
        },
    }


@app.post("/predict")
async def predict(request: Request):
    data = await request.body()
    try:
        y, sr = baca_wav(data)
    except Exception as e:
        return JSONResponse({"error": f"WAV tidak valid: {e}"}, status_code=400)

    if SIMPAN_REKAMAN:
        with open(NAMA_FILE_REKAMAN, "wb") as f:
            f.write(data)

    hasil = await run_in_threadpool(prediksi_emosi, y, sr)
    hasil["durasi_detik"] = round(len(y) / sr, 2)
    hasil["level_puncak"] = round(float(np.max(np.abs(y))), 3)
    hasil["waktu"] = datetime.now().isoformat(timespec="seconds")
    print(hasil)

    RIWAYAT.append({**hasil, "epoch": time.time()})
    if SIMPAN_CSV:
        catat_csv(hasil)
    return hasil