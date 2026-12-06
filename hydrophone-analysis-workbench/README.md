# Hydrophone Signal Analysis Workbench

A general-purpose Streamlit application for inspecting underwater audio recordings. MH370 hydroacoustic recordings are one possible research use case; the application does not identify sound sources or establish that a signal is related to MH370.

## Features in the current prototype

- Upload WAV, FLAC, or AIFF audio
- Display recording duration, sample rate, and channel count
- Plot waveform amplitude over time
- Generate a spectrogram
- Select a time interval and inspect basic amplitude measurements
- Export a CSV summary for the selected interval

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/
3. Connect GitHub and select this repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Scientific limitations

This prototype visualises audio. It does not estimate geographic bearing or source location, identify an aircraft, calibrate amplitude into sound-pressure level, or determine whether a recording is associated with MH370. Results depend on recording quality, calibration, channel configuration, and metadata. Preserve original files and document provenance.

## Next development stages

1. Add explicit channel selection for multi-channel recordings.
2. Add controlled band-pass filtering with visible parameters.
3. Add side-by-side interval comparison.
4. Add cross-correlation with clear limitations and validation.
5. Add exportable analysis reports and a reproducible test dataset.
