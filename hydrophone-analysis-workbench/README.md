# Hydrophone Signal Analysis Workbench

A general-purpose Streamlit tool for inspecting underwater audio. MH370 recordings are one possible research use case; this tool does not identify sound sources.

## Features
- WAV, FLAC, AIFF and MP3 upload
- Recording metadata, waveform and spectrogram
- Time-interval inspection and amplitude measurements
- CSV interval summary export

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push these files to GitHub, then connect the repository to Streamlit Community Cloud with `app.py` as the main file.

## Scientific limitations
This prototype does not estimate bearing or source location, identify an aircraft, calibrate amplitude into sound-pressure level, or determine whether a recording is related to MH370. A processed or pitch-shifted recording must not be treated as original scientific waveform data. Preserve provenance and original files.
