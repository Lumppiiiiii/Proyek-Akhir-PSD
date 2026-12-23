#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transformasi Karakter Suara Pria-Wanita Menggunakan Pergeseran Pitch dan
Formant pada Sinyal Ucapan  (Proyek Pengolahan Sinyal Digital 2026)

Perintah:
  prepare-id1 : buat manifest dari dataset ID1 (Zenodo 10.5281/zenodo.15862848)
  prepare-own : buat manifest dari rekaman sendiri (folder male/ dan female/)
  prepare     : ambil subset Common Voice Indonesian -> WAV 16 kHz mono + manifest
  convert   : ubah suara (pria->wanita / wanita->pria) dengan 4 varian
  evaluate  : ukur F0, formant (F1-F3), durasi, waktu proses + gambar spektrogram

Komponen PSD yang diimplementasikan sendiri (tanpa fungsi pitch_shift jadi):
  - STFT / inverse STFT (jendela Hann, overlap 75%)
  - Phase vocoder (time stretch) + resampling -> pergeseran pitch
  - Envelope spektrum via cepstrum + warping sumbu frekuensi -> pergeseran formant
  - Estimasi F0 dengan autokorelasi
  - Estimasi formant dengan LPC (autokorelasi + Levinson/Toeplitz + akar polinomial)

Dependensi: numpy, scipy, pandas, matplotlib  (+ ffmpeg untuk mengubah MP3 -> WAV)
"""
import argparse
import random
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.linalg import solve_toeplitz
from scipy.signal import get_window, resample_poly

SR = 16000          # sampling rate kerja
N_FFT = 1024        # panjang jendela STFT (64 ms)
HOP = 256           # hop STFT (overlap 75%)

# (rasio pitch, rasio formant) -> nilai awal; silakan di-tuning saat eksperimen
PRESETS = {
    "m2f": (1.70, 1.18),          # pria -> wanita
    "f2m": (1 / 1.70, 1 / 1.18),  # wanita -> pria (~0.59, ~0.85)
}
VARIANTS = ["resample_naif", "pitch_saja", "pitch_formant_terikat", "pitch_formant"]


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def read_wav(path): # Baca audio, lalu seragamkan jadi mono, skala -1 sampai 1, dan 16 kHz
    sr, x = wavfile.read(path if hasattr(path, "read") else str(path))   # path atau file-like
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128.0
    x = x.astype(np.float64)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x, SR


def write_wav(path, x, sr=SR): # Simpan suara ke file WAV, volumenya diturunkan kalau terlalu keras agar tidak pecah
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x)) if len(x) else 0
    if peak > 0.99:
        x = x * 0.99 / peak
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, (x * 32767).astype(np.int16))


def fix_length(y, n): # Samakan panjang sinyal: dipotong kalau kelebihan, ditambah nol kalau kurang
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


# --------------------------------------------------------------------------
# STFT / ISTFT
# --------------------------------------------------------------------------
def stft(x, n_fft=N_FFT, hop=HOP): # STFT: potong sinyal jadi frame-frame kecil (jendela Hann), lalu FFT untuk lihat frekuensinya
    win = get_window("hann", n_fft, fftbins=True)
    x = np.pad(x, (n_fft // 2, n_fft // 2))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(x[idx] * win, axis=1)          # (frame, bin)


def istft(S, length, n_fft=N_FFT, hop=HOP): # ISTFT: kembalikan frame frekuensi jadi sinyal suara, disusun tumpang tindih (overlap-add)
    win = get_window("hann", n_fft, fftbins=True)
    frames = np.fft.irfft(S, n=n_fft, axis=1) * win
    n = (S.shape[0] - 1) * hop + n_fft
    y = np.zeros(n)
    wsum = np.zeros(n)
    for i, f in enumerate(frames):
        y[i * hop:i * hop + n_fft] += f
        wsum[i * hop:i * hop + n_fft] += win ** 2
    y = y / np.maximum(wsum, 1e-8)
    return fix_length(y[n_fft // 2:], length)


# --------------------------------------------------------------------------
# Pergeseran pitch: phase vocoder (time stretch) + resampling
# --------------------------------------------------------------------------
def phase_vocoder(S, rate, hop=HOP, n_fft=N_FFT): # Phase vocoder: panjangkan atau pendekkan durasi suara tanpa mengubah pitch
    """Time stretch di domain STFT. rate<1 -> sinyal menjadi lebih panjang."""
    n_frames, n_bins = S.shape
    steps = np.arange(0, n_frames - 1, rate)
    omega = 2 * np.pi * hop * np.arange(n_bins) / n_fft   # kemajuan fase ideal per hop
    S = np.vstack([S, np.zeros((1, n_bins))])
    phase_acc = np.angle(S[0])
    out = np.empty((len(steps), n_bins), dtype=np.complex128)
    for i, t in enumerate(steps):
        k = int(t)
        frac = t - k
        a, b = S[k], S[k + 1]
        mag = (1 - frac) * np.abs(a) + frac * np.abs(b)
        out[i] = mag * np.exp(1j * phase_acc)
        dphi = np.angle(b) - np.angle(a) - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))  # unwrap ke [-pi, pi]
        phase_acc += omega + dphi                          # frekuensi sesaat
    return out


def pitch_shift_pv(x, ratio): # Geser pitch tanpa ubah durasi: regangkan dengan phase vocoder, lalu resample (formant masih ikut bergeser)
    """Naikkan pitch sebesar 'ratio' tanpa mengubah durasi.
    Langkah: stretch durasi x ratio (pitch tetap) -> resample 1/ratio.
    Catatan: formant ikut bergeser x ratio (efek 'chipmunk')."""
    if abs(ratio - 1) < 1e-4:
        return x.copy()
    S = stft(x)
    y = istft(phase_vocoder(S, 1.0 / ratio), int(round(len(x) * ratio)))
    f = Fraction(1.0 / ratio).limit_denominator(1000)
    y = resample_poly(y, f.numerator, f.denominator)
    return fix_length(y, len(x))


# --------------------------------------------------------------------------
# Pergeseran formant: warping envelope spektrum (cepstral)
# --------------------------------------------------------------------------
def warp_formants(x, scale, n_lifter=30): # Geser formant: ambil bentuk kasar spektrum lewat cepstrum, lalu geser sumbu frekuensinya
    """Geser formant x 'scale' tanpa menyentuh fase (pitch relatif tetap).
    Envelope = bagian quefrency rendah dari cepstrum log-magnitudo."""
    S = stft(x)
    logm = np.log(np.abs(S) + 1e-10)
    cep = np.fft.irfft(logm, n=N_FFT, axis=1)
    lift = np.zeros(N_FFT)
    lift[:n_lifter] = 1
    lift[-(n_lifter - 1):] = 1
    env = np.fft.rfft(cep * lift, axis=1).real          # log envelope per frame
    bins = np.arange(env.shape[1])
    warped = np.empty_like(env)
    for i in range(env.shape[0]):
        warped[i] = np.interp(bins / scale, bins, env[i])   # env'(k) = env(k/scale)
    gain = np.exp(np.clip(warped - env, -4, 4))
    return istft(S * gain, len(x))


def transform(x, pitch_ratio, formant_ratio, n_lifter=30): # Gabungan: geser pitch dulu, lalu koreksi formant supaya keduanya bisa diatur terpisah
    """Pitch x pitch_ratio dan formant x formant_ratio (independen)."""
    y = pitch_shift_pv(x, pitch_ratio)        # formant sudah ikut x pitch_ratio
    rel = formant_ratio / pitch_ratio         # sisa pergeseran formant yang diperlukan
    if abs(rel - 1) > 1e-3:
        y = warp_formants(y, rel, n_lifter)
    return y


def apply_variant(x, variant, pitch_ratio, formant_ratio): # Pilih 1 dari 4 skenario uji: baseline, pitch saja, formant terikat, atau metode usulan
    if variant == "resample_naif":            # baseline: durasi dan formant ikut berubah
        f = Fraction(1.0 / pitch_ratio).limit_denominator(1000)
        return resample_poly(x, f.numerator, f.denominator)
    if variant == "pitch_saja":               # formant dipertahankan
        return transform(x, pitch_ratio, 1.0)
    if variant == "pitch_formant_terikat":    # formant ikut pitch (phase vocoder murni)
        return transform(x, pitch_ratio, pitch_ratio)
    if variant == "pitch_formant":            # pitch dan formant diatur terpisah
        return transform(x, pitch_ratio, formant_ratio)
    raise ValueError(variant)


# --------------------------------------------------------------------------
# Analisis: F0 (autokorelasi) dan formant (LPC)
# --------------------------------------------------------------------------
def lpc_formants(frame, sr, order=None): # Cari formant pada satu frame dengan LPC: akar polinomialnya diubah jadi frekuensi (Hz)
    order = order or int(2 + sr / 1000)
    frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])      # pre-emphasis
    frame = frame * np.hamming(len(frame))
    r = np.correlate(frame, frame, "full")[len(frame) - 1:len(frame) + order]
    if r[0] < 1e-9:
        return np.array([])
    r[0] *= 1.0001
    a = solve_toeplitz(r[:order], r[1:order + 1])
    roots = np.roots(np.concatenate(([1.0], -a)))
    roots = roots[np.imag(roots) > 0.01]
    freqs = np.angle(roots) * sr / (2 * np.pi)
    bws = -np.log(np.abs(roots)) * sr / np.pi
    ok = (freqs > 90) & (freqs < sr / 2 - 100) & (bws < 400)
    return np.sort(freqs[ok])


def analyze(x, sr=SR, fmin=70, fmax=400, frame_ms=40, hop_ms=10, vthr=0.35): # Ukur F0 (autokorelasi) dan F1-F3 (LPC) dari frame yang bersuara, lalu ambil mediannya
    """Kembalikan F0 median dan F1-F3 median dari frame bersuara."""
    n, h = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    win = np.hanning(n)
    starts = np.arange(0, max(len(x) - n, 1), h)
    rms = np.array([np.sqrt(np.mean(x[s:s + n] ** 2)) for s in starts])
    gate = 0.1 * rms.max() if len(rms) else 0
    f0s, forms = [], []
    for s, e in zip(starts, rms):
        if e < gate:
            continue
        fr = x[s:s + n]
        if len(fr) < n:
            continue
        spec = np.fft.rfft(fr * win, 2 * n)
        r = np.fft.irfft(np.abs(spec) ** 2)[:n]
        if r[0] <= 0:
            continue
        r = r / r[0]
        lag = lag_min + int(np.argmax(r[lag_min:lag_max + 1]))
        if r[lag] < vthr:
            continue
        if 0 < lag < n - 1:                                  # interpolasi parabola
            a, b, c = r[lag - 1], r[lag], r[lag + 1]
            den = a - 2 * b + c
            lag = lag + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0)
        f0s.append(sr / lag)
        fm = lpc_formants(fr, sr)
        if len(fm) >= 3:
            forms.append(fm[:3])
    forms = np.array(forms)
    res = {"f0": float(np.median(f0s)) if f0s else np.nan}
    for i in range(3):
        res[f"F{i + 1}"] = float(np.median(forms[:, i])) if len(forms) else np.nan
    return res


# --------------------------------------------------------------------------
# Perintah: prepare
# --------------------------------------------------------------------------
def cmd_prepare(a): # Siapkan data Common Voice: baca daftar rekaman, lalu saring berdasarkan gender dan vote
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg tidak ditemukan. Install dulu (mis. `sudo apt install ffmpeg` "
                 "atau `choco install ffmpeg`).")
    df = pd.read_csv(a.tsv, sep="\t", quoting=3, low_memory=False)
    g = df["gender"].astype(str).str.lower()
    df["g"] = np.where(g.str.startswith("female"), "female",
                       np.where(g.str.startswith("male"), "male", "other"))
    df = df[df["g"] != "other"]
    if {"up_votes", "down_votes"} <= set(df.columns):
        df = df[(df["up_votes"] >= 2) & (df["down_votes"] == 0)]

    rng = random.Random(a.seed) # Pilih pembicara acak, ubah MP3 ke WAV 16 kHz, buang klip di luar 2-10 detik, lalu buat manifest.csv
    out = Path(a.out)
    rows = []
    for gender in ["male", "female"]:
        sub = df[df["g"] == gender]
        counts = sub.groupby("client_id").size()
        eligible = counts[counts >= a.clips_per_speaker].index.tolist()
        if len(eligible) < a.speakers:
            print(f"[!] hanya {len(eligible)} pembicara {gender} yang memenuhi syarat")
        chosen = rng.sample(eligible, min(a.speakers, len(eligible)))
        for si, cid in enumerate(chosen, 1):
            spk = f"{gender[0]}{si:02d}"                    # label anonim (aturan Common Voice)
            clips = sub[sub["client_id"] == cid].sample(frac=1, random_state=a.seed)
            kept = 0
            for _, r in clips.iterrows():
                if kept >= a.clips_per_speaker:
                    break
                src = Path(a.clips) / r["path"]
                dst = out / "wav" / gender / f"{spk}_{kept + 1:02d}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                                "-ac", "1", "-ar", str(SR), str(dst)], check=False)
                if not dst.exists():
                    continue
                x, _ = read_wav(dst)
                dur = len(x) / SR
                if not (2.0 <= dur <= 10.0):               # buang klip terlalu pendek/panjang
                    dst.unlink()
                    continue
                kept += 1
                rows.append({"id": dst.stem, "gender": gender, "speaker": spk,
                             "wav": str(dst), "sentence": r.get("sentence", ""),
                             "duration": round(dur, 2)})
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"Selesai: {len(man)} klip -> {out / 'manifest.csv'}")
    print(man.groupby("gender").size())


# --------------------------------------------------------------------------
# Perintah: prepare-id1  (dataset ID1: 44,1 kHz, mono, WAV 32-bit float)
# Format nama file: ID1 + [etnis L/T/J/M/S] + [gender F/M] + [no. pembicara] + OR-xxxx
# contoh: ID1JF06OR-0001.wav  -> etnis Jawa, wanita, pembicara 06, kalimat 0001
# --------------------------------------------------------------------------
ID1_PATTERN = re.compile(r"^ID1([LTJMS])([FM])(\d+)OR-(\d+)$", re.I)
ETNIS = {"L": "Bali", "T": "Batak", "J": "Jawa", "M": "Minang", "S": "Sunda"}


def cmd_prepare_id1(a):
    files = sorted(Path(a.root).rglob("*.wav"))
    by_spk = {}
    for f in files:
        m = ID1_PATTERN.match(f.stem)
        if not m:
            continue
        eth, g, num, _ = (v.upper() for v in m.groups())
        if a.etnis and eth != a.etnis.upper():
            continue
        spk = f"{eth}{g}{num}"
        d = by_spk.setdefault(spk, {"gender": "male" if g == "M" else "female",
                                    "etnis": ETNIS[eth], "files": []})
        d["files"].append(f)
    if not by_spk:
        sys.exit(f"Tidak ada file ID1...OR-xxxx.wav di '{a.root}'. Pastikan ID1.rar sudah diekstrak.")

    rng = random.Random(a.seed)
    rows = []
    for gender in ["male", "female"]:
        spks = sorted(s for s, v in by_spk.items() if v["gender"] == gender)
        if len(spks) < a.speakers:
            print(f"[!] hanya {len(spks)} pembicara {gender} tersedia")
        for spk in sorted(rng.sample(spks, min(a.speakers, len(spks)))):
            fl = by_spk[spk]["files"][:]
            rng.shuffle(fl)
            kept = 0
            for f in fl:
                if kept >= a.clips_per_speaker:
                    break
                x, _ = read_wav(f)
                dur = len(x) / SR
                if not (1.5 <= dur <= 10.0):
                    continue
                kept += 1
                rows.append({"id": f.stem, "gender": gender, "speaker": spk,
                             "etnis": by_spk[spk]["etnis"], "wav": str(f),
                             "duration": round(dur, 2)})
    man = pd.DataFrame(rows)
    if a.own:                                        # gabungkan dengan rekaman sendiri
        man = pd.concat([man, build_manifest_folder(a.own)], ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"Selesai: {len(man)} klip -> {out / 'manifest.csv'}")
    print(man.groupby(["gender", "etnis"]).size())


# --------------------------------------------------------------------------
# Perintah: prepare-own  (rekaman sendiri)
# Struktur folder:  <root>/male/andi_01.wav   <root>/female/sari_01.wav
# Nama pembicara = teks sebelum "_" pertama pada nama file.
# --------------------------------------------------------------------------
def build_manifest_folder(root):
    rows = []
    for gender in ["male", "female"]:
        folder = Path(root) / gender
        for f in sorted(folder.rglob("*.wav")):
            x, _ = read_wav(f)
            dur = len(x) / SR
            if not (1.0 <= dur <= 15.0):
                print(f"[!] dilewati (durasi {dur:.1f} s di luar 1-15 s): {f.name}")
                continue
            rows.append({"id": f"own_{f.stem}", "gender": gender,
                         "speaker": f.stem.split("_")[0], "etnis": "-",
                         "wav": str(f), "duration": round(dur, 2)})
    if not rows:
        sys.exit(f"Tidak ada WAV di '{root}/male' atau '{root}/female'.")
    return pd.DataFrame(rows)


def cmd_prepare_own(a):
    man = build_manifest_folder(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"Selesai: {len(man)} klip -> {out / 'manifest.csv'}")
    print(man.groupby("gender").size())
#ID1_PATTERN membaca etnis, gender, dan nomor pembicara 
# dari nama file. Contohnya ID1JF06OR-0001 berarti Jawa, wanita, pembicara 06.
#seed membuat pilihan acak yang sama bisa diulang.
#build_manifest_folder dan cmd_prepare_own menangani rekaman sendiri 
# dari folder male/ dan female/.


# --------------------------------------------------------------------------
# Perintah: convert
# --------------------------------------------------------------------------
def cmd_convert(a):
    out = Path(a.out)
    if a.input:
        if not a.gender:
            sys.exit("Gunakan --gender male|female untuk --input.")
        man = pd.DataFrame([{"id": Path(a.input).stem, "gender": a.gender,
                             "speaker": "x", "wav": a.input}])
    else:
        man = pd.read_csv(a.manifest)

    log = []
    for _, r in man.iterrows():
        x, _ = read_wav(r["wav"])
        direction = "m2f" if r["gender"] == "male" else "f2m"
        p, f = PRESETS[direction]
        if a.target_f0:                                      # rasio pitch adaptif
            f0 = analyze(x)["f0"]
            if not np.isnan(f0):
                p = float(np.clip(a.target_f0 / f0, 0.4, 2.5))
        for v in VARIANTS:
            t0 = time.perf_counter()
            y = apply_variant(x, v, p, f)
            dt = time.perf_counter() - t0
            dst = out / "converted" / f"{r['id']}__{v}.wav"
            write_wav(dst, y)
            log.append({"id": r["id"], "gender": r["gender"], "direction": direction,
                        "variant": v, "pitch_ratio": round(p, 3),
                        "formant_ratio": round(f, 3), "orig": r["wav"],
                        "converted": str(dst), "waktu_s": round(dt, 3)})
        print(f"ok: {r['id']} ({direction}, pitch x{p:.2f}, formant x{f:.2f})")
    pd.DataFrame(log).to_csv(out / "converted_manifest.csv", index=False)
#Setiap klip diubah dengan empat varian, w
# aktunya diukur, dan hasilnya dicatat. Arah konversi 
# ditentukan dari gender asal. Opsi target_f0 menghitung 
# rasio pitch sesuai F0 tiap pembicara.

# --------------------------------------------------------------------------
# Perintah: evaluate
# --------------------------------------------------------------------------
def cmd_evaluate(a):
    out = Path(a.out)
    man = pd.read_csv(out / "converted_manifest.csv")
    cache, rows = {}, []
    for _, r in man.iterrows():
        if r["orig"] not in cache:
            x, _ = read_wav(r["orig"])
            cache[r["orig"]] = (x, analyze(x))
        x, m0 = cache[r["orig"]]
        y, _ = read_wav(r["converted"])
        m1 = analyze(y)
        row = {"id": r["id"], "direction": r["direction"], "variant": r["variant"],
               "f0_asal": m0["f0"], "f0_baru": m1["f0"],
               "f0_rasio": m1["f0"] / m0["f0"],
               "durasi_rasio": len(y) / len(x), "waktu_s": r["waktu_s"]}
        for k in ["F1", "F2", "F3"]:
            row[f"{k}_rasio"] = m1[k] / m0[k]
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "hasil_evaluasi.csv", index=False)

    ring = res.groupby(["direction", "variant"]).agg(
        f0_baru=("f0_baru", "mean"), f0_rasio=("f0_rasio", "mean"),
        F1_rasio=("F1_rasio", "mean"), F2_rasio=("F2_rasio", "mean"),
        F3_rasio=("F3_rasio", "mean"), durasi_rasio=("durasi_rasio", "mean"),
        waktu_s=("waktu_s", "mean")).round(3)
    ring.to_csv(out / "ringkasan_evaluasi.csv")
    print(ring.to_string())

    # gambar spektrogram contoh: asli vs semua varian
    first = man["id"].iloc[0]
    sub = man[man["id"] == first]
    x0, _ = read_wav(sub["orig"].iloc[0])
    fig, axes = plt.subplots(1 + len(sub), 1, figsize=(9, 2.4 * (1 + len(sub))), sharex=False)
    axes[0].specgram(x0, NFFT=512, Fs=SR, noverlap=384, cmap="magma")
    axes[0].set_title(f"Asli ({first})")
    for ax, (_, r) in zip(axes[1:], sub.iterrows()):
        y, _ = read_wav(r["converted"])
        ax.specgram(y, NFFT=512, Fs=SR, noverlap=384, cmap="magma")
        ax.set_title(f"{r['variant']}  (pitch x{r['pitch_ratio']}, formant x{r['formant_ratio']})")
    for ax in axes:
        ax.set_ylim(0, 5000)
        ax.set_ylabel("Hz")
    axes[-1].set_xlabel("Waktu (s)")
    fig.tight_layout()
    fig.savefig(out / "spektrogram_contoh.png", dpi=150)
    print(f"Tersimpan: {out / 'hasil_evaluasi.csv'}, ringkasan_evaluasi.csv, spektrogram_contoh.png")
#Suara asli dan hasil diukur, lalu dihitung rasio 
# hasil terhadap asli. Rata-ratanya per arah dan varian 
# disimpan ke CSV, ditambah gambar spektrogram. cache mencegah suara
#  asli dianalisis berulang.


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("prepare-id1", help="manifest dari dataset ID1 (folder hasil ekstrak ID1.rar)")
    p.add_argument("--root", required=True, help="folder hasil ekstrak ID1.rar")
    p.add_argument("--out", default="data")
    p.add_argument("--speakers", type=int, default=3, help="pembicara per gender")
    p.add_argument("--clips-per-speaker", type=int, default=3)
    p.add_argument("--etnis", choices=list("LTJMS"), help="batasi satu etnis (mis. J = Jawa)")
    p.add_argument("--own", help="folder rekaman sendiri (berisi male/ dan female/) untuk digabung")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_prepare_id1)

    p = sp.add_parser("prepare-own", help="manifest dari rekaman sendiri")
    p.add_argument("--root", required=True, help="folder berisi male/ dan female/")
    p.add_argument("--out", default="data")
    p.set_defaults(fn=cmd_prepare_own)

    p = sp.add_parser("prepare", help="subset Common Voice -> WAV + manifest")
    p.add_argument("--tsv", required=True, help="mis. cv-corpus-xx/id/validated.tsv")
    p.add_argument("--clips", required=True, help="folder clips/ berisi MP3")
    p.add_argument("--out", default="data")
    p.add_argument("--speakers", type=int, default=5, help="pembicara per gender")
    p.add_argument("--clips-per-speaker", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_prepare)

    p = sp.add_parser("convert", help="ubah suara (4 varian)")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--input", help="satu file WAV (alternatif manifest)")
    p.add_argument("--gender", choices=["male", "female"], help="gender asal untuk --input")
    p.add_argument("--target-f0", type=float, help="F0 target (Hz); default pakai preset")
    p.add_argument("--out", default="out")
    p.set_defaults(fn=cmd_convert)

    p = sp.add_parser("evaluate", help="hitung metrik + spektrogram")
    p.add_argument("--out", default="out")
    p.set_defaults(fn=cmd_evaluate)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
#Bagian ini mendaftarkan perintah prepare-id1, 
# convert, evaluate, dan lainnya. a.fn(a) menjalankan fungsi yang sesuai. 
# Untuk mendapat 12 klip seperti di laporan,
#  pakai --etnis J --speakers 2, karena nilai bawaan --speakers adalah 3.