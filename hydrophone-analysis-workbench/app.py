
import io
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

st.set_page_config(
    page_title="Hydrophone Signal Analysis Workbench",
    layout="wide"
)

st.title("Hydrophone Signal Analysis Workbench")
st.caption(
    "A tool for inspecting underwater audio recordings. "
    "It does not identify the source of a sound."
)

uploaded = st.file_uploader(
    "Upload an audio recording",
    type=["wav", "flac", "aiff", "aif", "mp3"]
)

if uploaded is None:
    st.info("Upload a WAV, FLAC, AIFF or MP3 recording to begin.")
    st.markdown("""
    ### Current features
    - Audio metadata
    - Waveform visualisation
    - Spectrogram generation
    - Time interval inspection
    - Amplitude measurements
    - CSV export
    """)
    st.stop()

try:
    file_bytes = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()

    if suffix == ".mp3":
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "input.mp3"
            output_path = Path(temp_dir) / "decoded.wav"

            input_path.write_bytes(file_bytes)

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            subprocess.run(
                [
                    ffmpeg, "-y", "-i", str(input_path),
                    "-vn", "-acodec", "pcm_s16le",
                    str(output_path)
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            audio, sample_rate = sf.read(
                output_path, always_2d=True
            )
    else:
        audio, sample_rate = sf.read(
            io.BytesIO(file_bytes), always_2d=True
        )

except Exception as exc:
    st.error(f"Could not read audio: {exc}")
    st.stop()

if audio.size == 0:
    st.error("The uploaded audio file is empty.")
    st.stop()

channels = audio.shape[1]
duration = len(audio) / sample_rate

mono = (
    np.mean(audio, axis=1)
    if channels > 1
    else audio[:, 0]
)

st.subheader("Recording information")

c1, c2, c3 = st.columns(3)
c1.metric("Duration", f"{duration:.2f} seconds")
c2.metric("Sample rate", f"{sample_rate:,} Hz")
c3.metric("Channels", str(channels))

st.subheader("1. Waveform")

stride = max(1, len(mono) // 200_000)
time_axis = np.arange(0, len(mono), stride) / sample_rate

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(time_axis, mono[::stride], linewidth=0.45)
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("Audio waveform")
ax.grid(True, alpha=0.25)

st.pyplot(fig)
plt.close(fig)

st.subheader("2. Spectrogram")

max_points = 2_000_000
analysis_signal = mono

if len(analysis_signal) > max_points:
    factor = int(np.ceil(len(analysis_signal) / max_points))
    analysis_signal = analysis_signal[::factor]
    effective_rate = sample_rate / factor
    st.warning("Spectrogram uses a decimated preview.")
else:
    effective_rate = sample_rate

if len(analysis_signal) >= 32:
    nperseg = min(
        1024,
        max(32, 2 ** int(np.floor(np.log2(len(analysis_signal)))))
    )

    frequencies, times, power = spectrogram(
        analysis_signal,
        fs=effective_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
        mode="psd"
    )

    power_db = 10 * np.log10(power + 1e-15)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    mesh = ax.pcolormesh(
        times, frequencies, power_db,
        shading="auto", cmap="magma"
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram")
    fig.colorbar(mesh, ax=ax, label="Power (dB)")

    st.pyplot(fig)
    plt.close(fig)

st.subheader("3. Inspect a time interval")

start_time, end_time = st.slider(
    "Select interval (seconds)",
    min_value=0.0,
    max_value=float(duration),
    value=(0.0, float(duration))
)

start_index = int(start_time * sample_rate)
end_index = min(
    len(mono),
    max(start_index + 1, int(end_time * sample_rate))
)

segment = mono[start_index:end_index]

rms = float(np.sqrt(np.mean(segment ** 2)))
peak = float(np.max(np.abs(segment)))
selected_duration = len(segment) / sample_rate

m1, m2, m3 = st.columns(3)
m1.metric("Selected duration", f"{selected_duration:.3f} s")
m2.metric("RMS amplitude", f"{rms:.6g}")
m3.metric("Peak amplitude", f"{peak:.6g}")

st.caption(
    "These are digital amplitude measurements, not calibrated "
    "underwater sound-pressure levels."
)

if len(segment) >= 32:
    n = min(
        1024,
        max(32, 2 ** int(np.floor(np.log2(len(segment)))))
    )

    f, t, p = spectrogram(
        segment,
        fs=sample_rate,
        nperseg=n,
        noverlap=n // 2,
        scaling="density",
        mode="psd"
    )

    fig, ax = plt.subplots(figsize=(12, 3.5))
    mesh = ax.pcolormesh(
        t + start_time,
        f,
        10 * np.log10(p + 1e-15),
        shading="auto",
        cmap="magma"
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Selected interval spectrogram")
    fig.colorbar(mesh, ax=ax, label="Power (dB)")

    st.pyplot(fig)
    plt.close(fig)

summary = pd.DataFrame([{
    "filename": uploaded.name,
    "sample_rate_hz": sample_rate,
    "channels": channels,
    "interval_start_s": start_time,
    "interval_end_s": end_time,
    "interval_duration_s": selected_duration,
    "rms_amplitude": rms,
    "peak_amplitude": peak
}])

st.download_button(
    "Download interval summary CSV",
    data=summary.to_csv(index=False).encode("utf-8"),
    file_name="hydrophone_analysis.csv",
    mime="text/csv"
)

st.divider()
st.caption(
    "This application visualises audio. It does not establish "
    "source identity, geographic location or an MH370 connection."
)
