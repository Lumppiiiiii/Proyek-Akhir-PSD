# -*- coding: utf-8 -*-
"""
Aplikasi demo Voice Changer (Streamlit) - Proyek Pengolahan Sinyal Digital 2026
Jalankan:  streamlit run app.py      (butuh Streamlit >= 1.39 untuk tombol rekam)
File ini memakai fungsi pengolahan sinyal di voice_changer_psd.py (satu folder).
"""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import wavfile
from scipy.signal import lfilter

import voice_changer_psd as vc

SR = vc.SR
MAX_DETIK = 15
ARAH = {"Pria → Wanita": "m2f", "Wanita → Pria": "f2m"}
PENJELASAN = {
    "resample_naif": "Baseline: hanya resampling. Pitch naik, tapi durasi dan formant ikut berubah.",
    "pitch_saja": "Pitch digeser (phase vocoder), formant dipertahankan. Suara berubah tinggi/rendah tapi karakter gender belum berubah.",
    "pitch_formant_terikat": "Pitch digeser dan formant ikut bergeser sebesar rasio pitch (efek 'chipmunk').",
    "pitch_formant": "Metode usulan: pitch dan formant diatur terpisah lewat dua slider.",
}


# ------------------------------------------------------------------ fungsi bantu
def wav_bytes(x):
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x)) if len(x) else 0
    if peak > 0.99 or (0 < peak < 0.3):          # normalisasi agar enak didengar
        x = x * 0.9 / peak
    buf = io.BytesIO()
    wavfile.write(buf, SR, (x * 32767).astype(np.int16))
    return buf.getvalue()


def suara_sintetis(f0, forms, dur=3.0):
    n = int(SR * dur)
    t = np.arange(n) / SR
    ph = np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 3 * t))) / SR
    y = np.zeros(n)
    y[np.where(np.diff(np.floor(ph)) > 0)[0]] = 1
    for F, B in zip(forms, [80, 100, 120]):
        r = np.exp(-np.pi * B / SR)
        th = 2 * np.pi * F / SR
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    y *= 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t) ** 2
    return y / np.max(np.abs(y)) * 0.5


@st.cache_data(show_spinner=False)
def scan_id1(root):
    items = []
    for f in sorted(Path(root).rglob("*.wav")):
        m = vc.ID1_PATTERN.match(f.stem)
        if not m:
            continue
        eth, g, num, utt = (v.upper() for v in m.groups())
        items.append({"label": f"{f.stem}  ({vc.ETNIS[eth]}, {'pria' if g == 'M' else 'wanita'})",
                      "path": str(f), "gender": "male" if g == "M" else "female"})
    return items


@st.cache_data(show_spinner="Memproses 4 varian...")
def proses_semua(x, p, f):
    import time
    hasil = {}
    for v in vc.VARIANTS:
        t0 = time.perf_counter()
        y = vc.apply_variant(x, v, p, f)
        hasil[v] = (y, time.perf_counter() - t0)
    return hasil


@st.cache_data(show_spinner="Menganalisis F0 dan formant...")
def analisis(x):
    return vc.analyze(x)


def tabel_metrik(x, hasil):
    a0 = analisis(x)
    baris = [{"Sinyal": "asli", "F0 (Hz)": a0["f0"], "F1 (Hz)": a0["F1"], "F2 (Hz)": a0["F2"],
              "F3 (Hz)": a0["F3"], "Rasio F0": 1.0, "Rasio F1": 1.0, "Rasio F2": 1.0,
              "Rasio F3": 1.0, "Rasio durasi": 1.0, "Waktu proses (s)": np.nan}]
    for v, (y, dt) in hasil.items():
        a1 = analisis(y)
        baris.append({"Sinyal": v, "F0 (Hz)": a1["f0"], "F1 (Hz)": a1["F1"], "F2 (Hz)": a1["F2"],
                      "F3 (Hz)": a1["F3"], "Rasio F0": a1["f0"] / a0["f0"],
                      "Rasio F1": a1["F1"] / a0["F1"], "Rasio F2": a1["F2"] / a0["F2"],
                      "Rasio F3": a1["F3"] / a0["F3"], "Rasio durasi": len(y) / len(x),
                      "Waktu proses (s)": dt})
    return pd.DataFrame(baris).round(3)


def fig_spektrogram(x, hasil, pilihan):
    fig, axes = plt.subplots(1 + len(pilihan), 1, figsize=(9, 2.3 * (1 + len(pilihan))))
    axes = np.atleast_1d(axes)
    axes[0].specgram(x, NFFT=512, Fs=SR, noverlap=384, cmap="magma")
    axes[0].set_title("Asli")
    for ax, v in zip(axes[1:], pilihan):
        ax.specgram(hasil[v][0], NFFT=512, Fs=SR, noverlap=384, cmap="magma")
        ax.set_title(v)
    for ax in axes:
        ax.set_ylim(0, 5000)
        ax.set_ylabel("Hz")
    axes[-1].set_xlabel("Waktu (s)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ antarmuka
def main():
    st.set_page_config(page_title="Voice Changer PSD", layout="wide")
    st.title("Voice Changer: Transformasi Karakter Suara Pria-Wanita")
    st.caption("Proyek Pengolahan Sinyal Digital 2026 · pergeseran pitch (phase vocoder) "
               "dan formant (envelope cepstrum) secara terpisah")

    x, arah_awal, kunci = None, 0, "x"
    with st.sidebar:
        st.header("1. Sumber suara")
        sumber = st.radio("Pilih sumber", ["Rekam dari mikrofon", "Unggah WAV",
                                           "Contoh dari ID1", "Contoh sintetis"])
        if sumber == "Rekam dari mikrofon":
            if hasattr(st, "audio_input"):
                rec = st.audio_input("Tekan untuk merekam (bicara 3-8 detik)")
                if rec is not None:
                    x, _ = vc.read_wav(rec)
            else:
                st.warning("Streamlit kamu belum mendukung perekaman. Jalankan "
                           "`pip install -U streamlit` (butuh versi 1.39 ke atas), atau pakai Unggah WAV.")
        elif sumber == "Unggah WAV":
            up = st.file_uploader("File WAV", type=["wav"])
            if up is not None:
                x, _ = vc.read_wav(up)
        elif sumber == "Contoh dari ID1":
            root = st.text_input("Folder ID1 (hasil ekstrak ID1.rar)", "ID1")
            items = scan_id1(root) if Path(root).exists() else []
            if not items:
                st.warning("File ID1 tidak ditemukan. Cek nama folder.")
            else:
                pilih = st.selectbox("Pilih rekaman", items, format_func=lambda d: d["label"])
                x, _ = vc.read_wav(pilih["path"])
                arah_awal = 0 if pilih["gender"] == "male" else 1
                kunci = pilih["path"]
        else:
            jenis = st.radio("Suara buatan", ["Pria (F0 120 Hz)", "Wanita (F0 210 Hz)"])
            if jenis.startswith("Pria"):
                x, arah_awal = suara_sintetis(120, [600, 1200, 2500]), 0
            else:
                x, arah_awal = suara_sintetis(210, [750, 1500, 2900]), 1

        st.header("2. Pengaturan")
        arah_label = st.radio("Arah transformasi", list(ARAH), index=arah_awal, key=f"arah_{kunci}")
        kode = ARAH[arah_label]
        p0, f0 = vc.PRESETS[kode]
        p = st.slider("Rasio pitch", 0.40, 2.50, float(round(p0, 2)), 0.01, key=f"p_{kode}")
        f = st.slider("Rasio formant", 0.60, 1.60, float(round(f0, 2)), 0.01, key=f"f_{kode}")
        st.caption("Rasio > 1 menaikkan, < 1 menurunkan. Preset adalah nilai awal.")

    if x is None:
        st.info("Pilih atau rekam suara di panel kiri untuk memulai.")
        return
    if len(x) > MAX_DETIK * SR:
        x = x[:MAX_DETIK * SR]
        st.warning(f"Rekaman dipotong menjadi {MAX_DETIK} detik pertama.")
    x = np.ascontiguousarray(x, dtype=np.float64)

    hasil = proses_semua(x, float(p), float(f))

    tab1, tab2, tab3 = st.tabs(["🎧 Dengar", "📊 Spektrogram", "📐 Metrik"])
    with tab1:
        st.subheader("Suara asli")
        st.audio(wav_bytes(x), format="audio/wav")
        st.subheader(f"Hasil ({arah_label}, pitch ×{p:.2f}, formant ×{f:.2f})")
        kol = st.columns(2)
        for i, (v, (y, _)) in enumerate(hasil.items()):
            with kol[i % 2]:
                st.markdown(f"**{v}**")
                st.caption(PENJELASAN[v])
                data = wav_bytes(y)
                st.audio(data, format="audio/wav")
                st.download_button("Unduh WAV", data, file_name=f"{v}.wav",
                                   mime="audio/wav", key=f"dl_{v}")
    with tab2:
        pilihan = st.multiselect("Bandingkan dengan suara asli", list(hasil),
                                 default=["pitch_saja", "pitch_formant"])
        if pilihan:
            fig = fig_spektrogram(x, hasil, pilihan)
            st.pyplot(fig)
            plt.close(fig)
        st.caption("Jarak antar garis harmonik = pitch. Pita terang lebar = formant. "
                   "Perhatikan formant yang hanya bergeser pada varian tertentu.")
    with tab3:
        st.dataframe(tabel_metrik(x, hasil), hide_index=True)
        st.caption("F0 dengan autokorelasi, formant dengan LPC. Pada rekaman nyata, estimasi formant "
                   "bisa berisik sehingga rasio tidak persis sama dengan target.")


if __name__ == "__main__":
    main()
