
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

from scipy.signal import (
    spectrogram,
    correlate,
    correlation_lags,
    resample_poly
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hydrophone Signal Analysis Workbench",
    layout="wide"
)

st.title("Hydrophone Signal Analysis Workbench")

st.caption(
    "A tool for inspecting underwater audio recordings. "
    "It does not identify the source of a sound."
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def prepare_signal(signal, max_points=2_000_000):
    """Reduce signal size for visualisation."""

    if len(signal) <= max_points:
        return signal, 1

    factor = int(np.ceil(len(signal) / max_points))

    reduced = resample_poly(
        signal,
        up=1,
        down=factor
    )

    return reduced, factor


def plot_waveform(signal, sample_rate, title):
    """Display waveform."""

    stride = max(1, len(signal) // 200_000)

    time_axis = (
        np.arange(0, len(signal), stride) / sample_rate
    )

    fig, ax = plt.subplots(figsize=(12, 3.5))

    ax.plot(
        time_axis,
        signal[::stride],
        linewidth=0.45
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)


def plot_spectrogram(signal, sample_rate, title, offset=0):
    """Generate a spectrogram."""

    signal, factor = prepare_signal(signal)

    effective_rate = sample_rate / factor

    if len(signal) < 32:
        st.warning("Not enough samples for spectrogram analysis.")
        return

    nperseg = min(
        1024,
        max(32, 2 ** int(np.floor(np.log2(len(signal)))))
    )

    frequencies, times, power = spectrogram(
        signal,
        fs=effective_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
        mode="psd"
    )

    power_db = 10 * np.log10(power + 1e-15)

    fig, ax = plt.subplots(figsize=(12, 4))

    mesh = ax.pcolormesh(
        times + offset,
        frequencies,
        power_db,
        shading="auto",
        cmap="magma"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)

    fig.colorbar(
        mesh,
        ax=ax,
        label="Power (dB)"
    )

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded = st.file_uploader(
    "Upload an audio recording",
    type=["wav", "flac", "aiff", "aif", "mp3"]
)

if uploaded is None:

    st.info(
        "Upload a WAV, FLAC, AIFF or MP3 recording to begin."
    )

    st.markdown("""
    ### Features

    - Audio metadata
    - Individual channel waveform visualisation
    - Individual channel spectrograms
    - Time interval inspection
    - RMS and peak amplitude measurements
    - Channel comparison
    - Cross-correlation and relative lag estimation
    - CSV export
    """)

    st.stop()


# --------------------------------------------------
# AUDIO DECODING
# --------------------------------------------------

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
                    ffmpeg,
                    "-y",
                    "-i",
                    str(input_path),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    str(output_path)
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            audio, sample_rate = sf.read(
                output_path,
                always_2d=True
            )

    else:

        audio, sample_rate = sf.read(
            io.BytesIO(file_bytes),
            always_2d=True
        )

except Exception as exc:

    st.error(f"Could not read audio: {exc}")
    st.stop()


if audio.size == 0:

    st.error("The uploaded audio file is empty.")
    st.stop()


if not np.all(np.isfinite(audio)):

    st.error("The recording contains invalid numerical values.")
    st.stop()


# --------------------------------------------------
# RECORDING INFORMATION
# --------------------------------------------------

channels = audio.shape[1]
st.subheader("Channel diagnostics")

for i in range(channels):
    ch = audio[:, i]

    st.write(f"### Channel {i + 1}")
    st.write({
        "RMS": float(np.sqrt(np.mean(ch ** 2))),
        "Peak": float(np.max(np.abs(ch))),
        "Minimum": float(np.min(ch)),
        "Maximum": float(np.max(ch)),
        "Non-zero samples": int(np.count_nonzero(ch)),
        "Total samples": len(ch)
    })
duration = len(audio) / sample_rate

st.subheader("1. Recording information")

c1, c2, c3 = st.columns(3)

c1.metric("Duration", f"{duration:.2f} seconds")
c2.metric("Sample rate", f"{sample_rate:,} Hz")
c3.metric("Channels", str(channels))

st.write(f"**Filename:** {uploaded.name}")

st.write(
    f"**Total samples per channel:** {len(audio):,}"
)


# --------------------------------------------------
# INDIVIDUAL CHANNEL INSPECTION
# --------------------------------------------------

st.subheader("2. Individual channel inspection")

st.caption(
    "Each channel is displayed independently. "
    "Channel numbers refer to the audio file's channel order."
)

channel_tabs = st.tabs(
    [f"Channel {i + 1}" for i in range(channels)]
)

for i, tab in enumerate(channel_tabs):

    with tab:

        channel_signal = audio[:, i]

        st.write(f"### Channel {i + 1}")

        plot_waveform(
            channel_signal,
            sample_rate,
            f"Channel {i + 1} waveform"
        )

        plot_spectrogram(
            channel_signal,
            sample_rate,
            f"Channel {i + 1} spectrogram"
        )

        channel_rms = float(
            np.sqrt(np.mean(channel_signal ** 2))
        )

        channel_peak = float(
            np.max(np.abs(channel_signal))
        )

        m1, m2 = st.columns(2)

        m1.metric(
            "RMS amplitude",
            f"{channel_rms:.6g}"
        )

        m2.metric(
            "Peak amplitude",
            f"{channel_peak:.6g}"
        )


# --------------------------------------------------
# TIME INTERVAL INSPECTION
# --------------------------------------------------

st.subheader("3. Inspect a time interval")

start_time, end_time = st.slider(
    "Select interval (seconds)",
    min_value=0.0,
    max_value=float(duration),
    value=(0.0, float(duration))
)

start_index = int(start_time * sample_rate)

end_index = min(
    len(audio),
    max(
        start_index + 1,
        int(end_time * sample_rate)
    )
)

selected_audio = audio[start_index:end_index]

selected_duration = (
    len(selected_audio) / sample_rate
)

st.write(
    f"Selected interval: {start_time:.3f} s "
    "to "
    f"{end_time:.3f} s"
)


# --------------------------------------------------
# CHANNEL METRICS
# --------------------------------------------------

st.subheader("4. Channel amplitude comparison")

channel_results = []

for i in range(channels):

    segment = selected_audio[:, i]

    rms = float(
        np.sqrt(np.mean(segment ** 2))
    )

    peak = float(
        np.max(np.abs(segment))
    )

    channel_results.append({
        "channel": i + 1,
        "rms_amplitude": rms,
        "peak_amplitude": peak
    })


channel_df = pd.DataFrame(channel_results)

st.dataframe(
    channel_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# SELECTED CHANNEL COMPARISON
# --------------------------------------------------

st.subheader("5. Compare two channels")

if channels < 2:

    st.info(
        "Channel comparison requires at least two channels."
    )

else:

    col1, col2 = st.columns(2)

    with col1:

        channel_a = st.selectbox(
            "First channel",
            options=list(range(channels)),
            format_func=lambda x: f"Channel {x + 1}",
            index=0
        )

    with col2:

        channel_b = st.selectbox(
            "Second channel",
            options=list(range(channels)),
            format_func=lambda x: f"Channel {x + 1}",
            index=1
        )

    if channel_a == channel_b:

        st.warning(
            "Select two different channels."
        )

    else:

        signal_a = selected_audio[:, channel_a]
        signal_b = selected_audio[:, channel_b]

        st.write("### Waveform comparison")

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(12, 5)
        )

        for ax, signal, channel_number in [
            (axes[0], signal_a, channel_a + 1),
            (axes[1], signal_b, channel_b + 1)
        ]:

            stride = max(
                1,
                len(signal) // 100_000
            )

            times = (
                np.arange(0, len(signal), stride)
                / sample_rate
            ) + start_time

            ax.plot(
                times,
                signal[::stride],
                linewidth=0.5
            )

            ax.set_ylabel("Amplitude")
            ax.set_title(f"Channel {channel_number}")
            ax.grid(True, alpha=0.25)

        axes[1].set_xlabel("Time (seconds)")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.write("### Cross-correlation")

        st.caption(
            "Cross-correlation measures similarity between "
            "the selected channel signals at different time shifts."
        )

        max_allowed_lag = min(
            2.0,
            selected_duration / 2
        )

        if max_allowed_lag < 0.001:

            st.warning(
                "The selected interval is too short "
                "for a useful lag comparison."
            )

        else:

            max_lag_seconds = st.slider(
                "Maximum lag to inspect (seconds)",
                min_value=0.001,
                max_value=float(max_allowed_lag),
                value=float(min(0.1, max_allowed_lag)),
                step=0.001
            )

            if st.button("Calculate cross-correlation"):

                # Limit data size for computation.
                stride = max(
                    1,
                    int(np.ceil(len(signal_a) / 200_000))
                )

                x = signal_a[::stride].astype(float)
                y = signal_b[::stride].astype(float)

                effective_rate = sample_rate / stride

                # Remove DC offset.
                x = x - np.mean(x)
                y = y - np.mean(y)

                norm = np.sqrt(
                    np.sum(x ** 2) *
                    np.sum(y ** 2)
                )

                if norm == 0:

                    st.error(
                        "Cross-correlation cannot be calculated "
                        "because one signal has zero variation."
                    )

                else:

                    # Correlate B against A.
                    corr = correlate(
                        y,
                        x,
                        mode="full",
                        method="fft"
                    )

                    corr = corr / norm

                    lags = correlation_lags(
                        len(y),
                        len(x),
                        mode="full"
                    )

                    lag_seconds = (
                        lags / effective_rate
                    )

                    valid = (
                        np.abs(lag_seconds)
                        <= max_lag_seconds
                    )

                    corr = corr[valid]
                    lag_seconds = lag_seconds[valid]

                    best_index = np.argmax(
                        np.abs(corr)
                    )

                    best_lag = float(
                        lag_seconds[best_index]
                    )

                    best_correlation = float(
                        corr[best_index]
                    )

                    st.success(
                        "Cross-correlation calculation completed."
                    )

                    r1, r2 = st.columns(2)

                    r1.metric(
                        "Estimated relative lag",
                        f"{best_lag * 1000:.3f} ms"
                    )

                    r2.metric(
                        "Correlation coefficient",
                        f"{best_correlation:.5f}"
                    )

                    fig, ax = plt.subplots(
                        figsize=(12, 3.5)
                    )

                    ax.plot(
                        lag_seconds * 1000,
                        corr,
                        linewidth=0.8
                    )

                    ax.axvline(
                        best_lag * 1000,
                        linestyle="--"
                    )

                    ax.set_xlabel(
                        "Lag (milliseconds)"
                    )

                    ax.set_ylabel(
                        "Normalised correlation"
                    )

                    ax.set_title(
                        "Cross-correlation between channels"
                    )

                    ax.grid(True, alpha=0.25)

                    st.pyplot(fig)
                    plt.close(fig)

                    st.info(
                        "Sign convention: a positive lag means "
                        "Channel B is estimated to be delayed "
                        "relative to Channel A. A negative lag "
                        "means Channel B is estimated to lead."
                    )

                    st.warning(
                        "This is a mathematical estimate, not a "
                        "validated acoustic arrival-time difference. "
                        "Recording provenance, channel calibration, "
                        "synchronisation and signal processing must "
                        "be checked before physical interpretation."
                    )


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

st.subheader("6. Export analysis")

summary = channel_df.copy()

summary.insert(
    0,
    "filename",
    uploaded.name
)

summary["sample_rate_hz"] = sample_rate
summary["total_duration_s"] = duration
summary["interval_start_s"] = start_time
summary["interval_end_s"] = end_time
summary["interval_duration_s"] = selected_duration

st.download_button(
    "Download channel analysis CSV",
    data=summary.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="hydrophone_channel_analysis.csv",
    mime="text/csv"
)


# --------------------------------------------------
# SCIENTIFIC LIMITATIONS
# --------------------------------------------------

st.divider()

st.caption(
    "This application visualises and compares digital audio signals. "
    "Channel order does not establish physical sensor identity. "
    "Amplitude values are not calibrated underwater sound-pressure "
    "levels. Cross-correlation does not establish source identity, "
    "geographic location, bearing or an MH370 connection."
)
