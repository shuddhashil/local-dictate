# Local Dictate

A private, offline, GPU-accelerated speech-to-text dictation application for Windows. Press **DICTATE**, speak naturally, press **STOP**, edit the result if needed, and copy or paste it into the application where you were working.

The selected everyday configuration is Distil-Whisper large-v3.5 running through faster-whisper/CTranslate2. It was chosen through same-recording tests on Indian-accented English instead of model marketing claims.

## What it includes

- Entirely local transcription after the initial installation
- Distil-Whisper large-v3.5 with CUDA `int8_float16`
- True batched decoding, batch size 2 and beam size 5
- Voice activity detection
- Conservative spectral cleanup for laptop microphones and steady fan noise
- Punctuation restoration
- Dark, editable result window
- Copy and optional paste-to-previous-application controls
- No microphone recordings or transcripts saved to disk
- Separate Whisper large-v3 maximum-accuracy fallback

## Windows requirements

- Windows 10 or 11, 64-bit
- NVIDIA GPU with at least 4 GB VRAM
- Current NVIDIA graphics driver
- Approximately 10 GB free disk space for the environment and downloaded models
- 64-bit Python 3.11

A full CUDA Toolkit installation is not required. The isolated environment installs the CUDA runtime libraries used by CTranslate2.

## Installation

1. Download this repository using **Code > Download ZIP** and extract it.
2. Install [64-bit Python 3.11](https://www.python.org/downloads/) if it is not already installed. Enable **Add Python to PATH** in the installer.
3. Double-click `Setup_Local_Dictate.bat`.
4. Wait while the isolated environment and approximately 3.5 GB of public model files are downloaded.
5. Double-click the new **Local Dictate** Desktop shortcut.

The installation is contained in the extracted folder. It does not replace an existing Python or Conda environment.

## Everyday use

1. Click **DICTATE**.
2. Speak.
3. Click **STOP** and wait for the editable transcript.
4. Use **COPY** or **PASTE TO PREVIOUS APP**.

For unusually important, name-heavy or difficult material, close the normal application and run `Launch_Max_Accuracy_LargeV3.bat`. Do not run both models simultaneously on a 4 GB GPU.

## Measured result on the development computer

Hardware: NVIDIA GTX 1650 4 GB, approximately 16 GB system RAM.

Across three controlled owner-voice comparisons containing 568 reference words:

| Configuration | Aggregate WER | Total transcription time |
|---|---:|---:|
| Whisper large-v3 | 6.51% (37 errors) | 84.64 s |
| Distil-large-v3.5 | **6.34% (36 errors)** | **45.97 s** |

On the final 185.25-second rigorous recording, Distil completed transcription in 19.99 seconds using approximately 1.79 GB total GPU memory. Results on other voices, microphones and computers will vary. Reading deviations were counted as errors, and the evaluation was not a general public ASR benchmark.

More details are in [BENCHMARKS.md](BENCHMARKS.md).

## Privacy

The application keeps microphone audio in memory and does not save WAV files or transcripts. The setup process uses the internet to install Python packages and download public model weights. Normal dictation works locally afterward.

## Models and licenses

This repository contains application code, not third-party model weights. Setup downloads:

- [Distil-Whisper large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [FullStop punctuation model](https://huggingface.co/oliverguhr/fullstop-punctuation-multilang-large)

Those dependencies and model weights retain their respective licenses.

## Limitations

- English dictation is the supported public workflow.
- Homophones, unfamiliar names and quietly spoken endings can still be wrong.
- This is a personal open-source utility, not a signed commercial installer.
- The maximum-accuracy model downloads additional model data on first use.
