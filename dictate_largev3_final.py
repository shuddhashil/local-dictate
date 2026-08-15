import os
import sys

# ---------------------------------------------------------
# Make pip-installed NVIDIA CUDA libraries visible to Whisper
# ---------------------------------------------------------

cublas_dir = os.path.join(
    sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "bin"
)

cudnn_dir = os.path.join(
    sys.prefix, "Lib", "site-packages", "nvidia", "cudnn", "bin"
)

os.environ["PATH"] = (
    cublas_dir
    + os.pathsep
    + cudnn_dir
    + os.pathsep
    + os.environ.get("PATH", "")
)

# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

import ctypes
import re
import threading
import time
import tkinter as tk
from tkinter import messagebox

import keyboard
import numpy as np
import pyperclip
import sounddevice as sd

from faster_whisper import BatchedInferencePipeline, WhisperModel
from deepmultilingualpunctuation import PunctuationModel


# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

SAMPLE_RATE = 16000
BATCH_SIZE = 2

# Low-glare production palette.
COLOR_BG = "#0b0f14"
COLOR_PANEL = "#111722"
COLOR_FIELD = "#171e2b"
COLOR_BORDER = "#273244"
COLOR_TEXT = "#edf2f7"
COLOR_MUTED = "#94a3b8"
COLOR_ACCENT = "#7567f8"
COLOR_ACCENT_HOVER = "#887cff"
COLOR_SUCCESS = "#35d39a"
COLOR_DANGER = "#f05d75"
COLOR_DANGER_HOVER = "#ff7187"
COLOR_SECONDARY = "#202a3a"
COLOR_SECONDARY_HOVER = "#2a374b"


# ---------------------------------------------------------
# Global model/recording state
# ---------------------------------------------------------

whisper_model = None
batched_whisper_model = None
punctuation_model = None

models_ready = False
recording = False
busy = False
audio_chunks = []
audio_stream = None
last_result = ""


# ---------------------------------------------------------
# Windows focus handling
# ---------------------------------------------------------

user32 = ctypes.windll.user32
last_target_window = None
our_window = None


def remember_active_window():
    global last_target_window

    current = user32.GetForegroundWindow()

    if current and current != our_window:
        last_target_window = current

    root.after(100, remember_active_window)


# ---------------------------------------------------------
# Load models in the background
# ---------------------------------------------------------

def load_models():
    global whisper_model
    global batched_whisper_model
    global punctuation_model
    global models_ready

    try:
        root.after(
            0,
            lambda: status_label.config(text="Loading Whisper large-v3...")
        )

        whisper_model = WhisperModel(
            "large-v3",
            device="cuda",
            compute_type="int8_float16"
        )

        batched_whisper_model = BatchedInferencePipeline(
            model=whisper_model
        )

        root.after(
            0,
            lambda: status_label.config(text="Loading punctuation model...")
        )

        punctuation_model = PunctuationModel()

        models_ready = True

        root.after(0, models_loaded)

    except Exception as e:
        error_text = f"{type(e).__name__}: {e}"
        print("\nMODEL LOAD ERROR:\n" + error_text + "\n")
        root.after(0, model_load_failed, error_text)


def models_loaded():
    main_button.config(
        text="DICTATE",
        state="normal",
        bg=COLOR_ACCENT,
        activebackground=COLOR_ACCENT_HOVER,
        fg=COLOR_TEXT
    )

    status_label.config(
        text="Ready  •  batched large-v3",
        fg=COLOR_SUCCESS,
    )


def model_load_failed(error_text):
    main_button.config(
        text="ERROR",
        state="disabled",
        bg=COLOR_DANGER
    )

    status_label.config(text="Model load failed", fg=COLOR_DANGER)

    messagebox.showerror(
        "Local Dictate - model load error",
        error_text
        + "\n\nRun Dictate_LargeV3_DEBUG.bat to see the full error."
    )


# ---------------------------------------------------------
# Microphone
# ---------------------------------------------------------

def audio_callback(indata, frames, time_info, status):
    if recording:
        audio_chunks.append(indata.copy())


# ---------------------------------------------------------
# Fourier-domain speech cleanup
# ---------------------------------------------------------

def smooth_band_mask(freqs):
    """
    Smooth speech-band mask:
      - suppress very low-frequency rumble
      - preserve useful speech frequencies
      - gently roll off extreme high frequencies
    """
    mask = np.ones_like(freqs, dtype=np.float32)

    # Low-frequency fade: 40 Hz -> 0, 90 Hz -> 1
    low0, low1 = 40.0, 90.0
    low = (freqs >= low0) & (freqs < low1)

    mask[freqs < low0] = 0.0

    mask[low] = 0.5 - 0.5 * np.cos(
        np.pi * (freqs[low] - low0) / (low1 - low0)
    )

    # High-frequency fade: 7000 Hz -> 1, 7900 Hz -> 0
    high0, high1 = 7000.0, 7900.0
    high = (freqs > high0) & (freqs <= high1)

    mask[freqs > high1] = 0.0

    mask[high] = 0.5 + 0.5 * np.cos(
        np.pi * (freqs[high] - high0) / (high1 - high0)
    )

    return mask


def enhance_audio(raw_int16):
    """
    Conservative Fourier-domain cleanup.

    The recording stays in RAM only. No WAV file is written.
    """
    x = raw_int16.reshape(-1).astype(np.float32) / 32768.0

    if x.size == 0:
        return x

    # Remove DC offset.
    x = x - np.mean(x)

    frame_size = 512
    hop = 128
    window = np.hanning(frame_size).astype(np.float32)

    original_length = len(x)

    if len(x) < frame_size:
        x = np.pad(x, (0, frame_size - len(x)))

    n_frames = 1 + int(np.ceil((len(x) - frame_size) / hop))
    total_len = (n_frames - 1) * hop + frame_size

    if total_len > len(x):
        x = np.pad(x, (0, total_len - len(x)))

    spectra = []
    frame_rms = []

    for i in range(n_frames):
        start = i * hop
        frame = x[start:start + frame_size]

        frame_rms.append(
            float(np.sqrt(np.mean(frame * frame) + 1e-12))
        )

        spectra.append(
            np.fft.rfft(frame * window)
        )

    spectra = np.asarray(spectra)

    magnitudes = np.abs(spectra)
    phases = np.exp(1j * np.angle(spectra))

    # Estimate steady background noise using the quietest 15% of frames.
    quiet_count = max(3, int(0.15 * n_frames))
    quiet_indices = np.argsort(frame_rms)[:quiet_count]

    noise_profile = np.median(
        magnitudes[quiet_indices],
        axis=0
    )

    # Conservative spectral subtraction.
    subtraction_strength = 0.75
    spectral_floor = 0.20

    cleaned_mag = (
        magnitudes
        - subtraction_strength * noise_profile[None, :]
    )

    cleaned_mag = np.maximum(
        cleaned_mag,
        spectral_floor * magnitudes
    )

    freqs = np.fft.rfftfreq(
        frame_size,
        d=1.0 / SAMPLE_RATE
    )

    cleaned_mag *= smooth_band_mask(freqs)[None, :]

    cleaned_spectra = cleaned_mag * phases

    # Inverse STFT / overlap-add reconstruction.
    y = np.zeros(total_len, dtype=np.float32)
    norm = np.zeros(total_len, dtype=np.float32)

    for i in range(n_frames):
        start = i * hop

        frame = np.fft.irfft(
            cleaned_spectra[i],
            n=frame_size
        ).astype(np.float32)

        y[start:start + frame_size] += frame * window
        norm[start:start + frame_size] += window * window

    valid = norm > 1e-8
    y[valid] /= norm[valid]

    y = y[:original_length]

    # Mild safety normalization.
    peak = float(np.max(np.abs(y))) if len(y) else 0.0

    if peak > 0.003:
        gain = min(0.92 / peak, 2.0)

        if gain > 1.05:
            y *= gain

    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------
# Text cleanup
# ---------------------------------------------------------

def fix_capitalization(text):
    if not text:
        return text

    # Lowercase common conjunctions when they are clearly mid-sentence.
    words = ("So", "Because", "But", "And", "Or", "Yet")
    pattern = r'(?<![.!?])(\s+)(' + "|".join(words) + r')\b'

    text = re.sub(
        pattern,
        lambda m: m.group(1) + m.group(2).lower(),
        text
    )

    # Capitalize first character.
    text = re.sub(
        r'^(\s*)([a-z])',
        lambda m: m.group(1) + m.group(2).upper(),
        text
    )

    # Capitalize after sentence-ending punctuation.
    text = re.sub(
        r'([.!?]\s+)([a-z])',
        lambda m: m.group(1) + m.group(2).upper(),
        text
    )

    # Clean spacing.
    text = re.sub(r'\s+([,.;:!?])', r'\1', text)
    text = re.sub(r'[ \t]+', ' ', text).strip()

    return text


# ---------------------------------------------------------
# Recording controls
# ---------------------------------------------------------

def start_recording():
    global recording
    global audio_chunks
    global audio_stream

    if not models_ready:
        return

    audio_chunks = []

    audio_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        callback=audio_callback
    )

    audio_stream.start()
    recording = True

    main_button.config(
        text="STOP",
        bg=COLOR_DANGER,
        activebackground=COLOR_DANGER_HOVER,
        fg=COLOR_TEXT
    )

    status_label.config(text="Listening  •  click STOP when finished", fg=COLOR_SUCCESS)


def stop_recording():
    global recording
    global busy
    global audio_stream

    recording = False
    busy = True

    audio_stream.stop()
    audio_stream.close()

    main_button.config(
        text="WORKING...",
        state="disabled",
        bg=COLOR_SECONDARY
    )

    status_label.config(text="Cleaning audio...", fg="#f6c453")

    threading.Thread(
        target=process_audio,
        daemon=True
    ).start()


# ---------------------------------------------------------
# Main dictation pipeline
# ---------------------------------------------------------

def process_audio():
    try:
        if not audio_chunks:
            root.after(0, finished_without_text)
            return

        raw_audio = np.concatenate(audio_chunks, axis=0)

        total_start = time.perf_counter()

        # 1) Fourier cleanup
        dsp_start = time.perf_counter()

        audio = enhance_audio(raw_audio)

        dsp_time = time.perf_counter() - dsp_start

        if audio.size == 0:
            root.after(0, finished_without_text)
            return

        # 2) Whisper large-v3 on GPU
        root.after(
            0,
            lambda: status_label.config(
                text="Transcribing with batched large-v3...",
                fg="#f6c453",
            )
        )

        whisper_start = time.perf_counter()

        segments_generator, info = batched_whisper_model.transcribe(
            audio,
            beam_size=5,
            patience=1.0,
            language="en",
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0,
            without_timestamps=True,
            batch_size=BATCH_SIZE
        )

        segments = list(segments_generator)

        text = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        ).strip()

        whisper_time = time.perf_counter() - whisper_start

        if not text:
            root.after(0, finished_without_text)
            return

        # 3) Punctuation restoration
        root.after(
            0,
            lambda: status_label.config(text="Finishing transcript...", fg="#f6c453")
        )

        punctuation_start = time.perf_counter()

        text = punctuation_model.restore_punctuation(text)
        text = fix_capitalization(text)

        punctuation_time = time.perf_counter() - punctuation_start
        total_time = time.perf_counter() - total_start

        root.after(
            0,
            finished,
            text,
            dsp_time,
            whisper_time,
            punctuation_time,
            total_time
        )

    except Exception as e:
        error_text = f"{type(e).__name__}: {e}"
        print("\nTRANSCRIPTION ERROR:\n" + error_text + "\n")
        root.after(0, show_error, error_text)


# ---------------------------------------------------------
# Visible result + optional copy/paste
# ---------------------------------------------------------

def copy_result():
    text = result_text.get("1.0", "end-1c").strip()

    if not text:
        status_label.config(text="Nothing to copy", fg=COLOR_MUTED)
        return

    pyperclip.copy(text)
    status_label.config(text="Result copied", fg=COLOR_SUCCESS)


def paste_result():
    text = result_text.get("1.0", "end-1c").strip()

    if not text:
        status_label.config(text="Nothing to paste", fg=COLOR_MUTED)
        return

    pyperclip.copy(text)

    if last_target_window:
        try:
            user32.SetForegroundWindow(last_target_window)
            time.sleep(0.25)
            keyboard.send("ctrl+v")
            status_label.config(text="Result pasted", fg=COLOR_SUCCESS)
            return
        except Exception:
            pass

    status_label.config(text="Copied  •  paste it where you want", fg=COLOR_SUCCESS)


def clear_result():
    global last_result

    last_result = ""
    result_text.delete("1.0", "end")
    status_label.config(text="Result cleared", fg=COLOR_MUTED)

def finished(
    text,
    dsp_time,
    whisper_time,
    punctuation_time,
    total_time
):
    global busy
    global last_result

    # Keep the result visible and editable instead of hiding it on the clipboard.
    last_result = text
    result_text.delete("1.0", "end")
    result_text.insert("1.0", text)
    result_text.see("1.0")

    print("\n--------------------------------------------------")
    print(text)
    print("--------------------------------------------------")
    print(f"Audio cleanup:      {dsp_time:.2f} seconds")
    print(f"Batched large-v3:   {whisper_time:.2f} seconds")
    print(f"Punctuation:        {punctuation_time:.2f} seconds")
    print(f"TOTAL:              {total_time:.2f} seconds")
    print()

    busy = False

    main_button.config(
        text="DICTATE",
        state="normal",
        bg=COLOR_ACCENT,
        activebackground=COLOR_ACCENT_HOVER,
        fg=COLOR_TEXT
    )

    status_label.config(
        text=f"Ready  •  result shown in {total_time:.1f}s",
        fg=COLOR_SUCCESS,
    )


def finished_without_text():
    global busy

    busy = False

    main_button.config(
        text="DICTATE",
        state="normal",
        bg=COLOR_ACCENT,
        activebackground=COLOR_ACCENT_HOVER,
        fg=COLOR_TEXT
    )

    status_label.config(text="No speech detected", fg=COLOR_MUTED)


def show_error(error_text):
    global busy

    busy = False

    main_button.config(
        text="DICTATE",
        state="normal",
        bg=COLOR_ACCENT,
        activebackground=COLOR_ACCENT_HOVER,
        fg=COLOR_TEXT
    )

    status_label.config(text="Error", fg=COLOR_DANGER)

    messagebox.showerror(
        "Local Dictate - large-v3 error",
        error_text
        + "\n\nThe transcription is still safe to retry."
    )


# ---------------------------------------------------------
# Button / close
# ---------------------------------------------------------

def toggle_recording():
    if busy or not models_ready:
        return

    if recording:
        stop_recording()
    else:
        start_recording()


def close_program():
    global recording

    recording = False

    try:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
    except Exception:
        pass

    root.destroy()


# ---------------------------------------------------------
# Floating interface
# ---------------------------------------------------------

root = tk.Tk()

root.title("Local Dictate")
root.attributes("-topmost", True)
root.resizable(True, True)
root.configure(bg=COLOR_BG)

window_width = 760
window_height = 510

screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()

x = screen_width - window_width - 30
y = screen_height - window_height - 80

root.geometry(
    f"{window_width}x{window_height}+{x}+{y}"
)
root.minsize(650, 440)


def make_action_button(parent, text, command, accent=False, width=14):
    normal = COLOR_ACCENT if accent else COLOR_SECONDARY
    hover = COLOR_ACCENT_HOVER if accent else COLOR_SECONDARY_HOVER
    button = tk.Button(
        parent,
        text=text,
        command=command,
        width=width,
        font=("Segoe UI", 9, "bold"),
        bg=normal,
        fg=COLOR_TEXT,
        activebackground=hover,
        activeforeground=COLOR_TEXT,
        relief="flat",
        borderwidth=0,
        cursor="hand2",
        padx=10,
        pady=8,
    )
    button.bind("<Enter>", lambda _event: button.config(bg=hover))
    button.bind("<Leave>", lambda _event: button.config(bg=normal))
    return button


def main_button_hover(entering):
    if str(main_button.cget("state")) != "normal":
        return
    if recording:
        color = COLOR_DANGER_HOVER if entering else COLOR_DANGER
    else:
        color = COLOR_ACCENT_HOVER if entering else COLOR_ACCENT
    main_button.config(bg=color)


def enable_dark_title_bar(window):
    """Ask Windows 10/11 to render the native title bar in dark mode."""
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        enabled = ctypes.c_int(1)
        for attribute in (20, 19):
            result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd,
                attribute,
                ctypes.byref(enabled),
                ctypes.sizeof(enabled),
            )
            if result == 0:
                break
    except Exception:
        pass


shell = tk.Frame(root, bg=COLOR_BG, padx=20, pady=16)
shell.pack(fill="both", expand=True)

header = tk.Frame(shell, bg=COLOR_BG)
header.pack(fill="x", pady=(0, 12))

brand_row = tk.Frame(header, bg=COLOR_BG)
brand_row.pack(fill="x")

tk.Label(
    brand_row,
    text="LOCAL DICTATE",
    font=("Segoe UI", 16, "bold"),
    bg=COLOR_BG,
    fg=COLOR_TEXT,
).pack(side="left")

tk.Label(
    brand_row,
    text="  GPU  •  PRIVATE  ",
    font=("Segoe UI", 8, "bold"),
    bg="#18302b",
    fg=COLOR_SUCCESS,
    padx=5,
    pady=4,
).pack(side="left", padx=(10, 0))

tk.Label(
    header,
    text="Batched Whisper large-v3  •  Everything stays on this computer",
    font=("Segoe UI", 9),
    bg=COLOR_BG,
    fg=COLOR_MUTED,
).pack(anchor="w", pady=(4, 0))

control_panel = tk.Frame(
    shell,
    bg=COLOR_PANEL,
    highlightbackground=COLOR_BORDER,
    highlightthickness=1,
    padx=16,
    pady=13,
)
control_panel.pack(fill="x", pady=(0, 14))

main_button = tk.Button(
    control_panel,
    text="LOADING...",
    command=toggle_recording,
    font=("Segoe UI", 12, "bold"),
    state="disabled",
    bg=COLOR_SECONDARY,
    fg=COLOR_TEXT,
    disabledforeground=COLOR_MUTED,
    activebackground=COLOR_ACCENT_HOVER,
    activeforeground=COLOR_TEXT,
    relief="flat",
    borderwidth=0,
    cursor="hand2",
    width=22,
    height=2,
)

main_button.pack()
main_button.bind("<Enter>", lambda _event: main_button_hover(True))
main_button.bind("<Leave>", lambda _event: main_button_hover(False))

status_label = tk.Label(
    control_panel,
    text="Starting...",
    font=("Segoe UI", 9),
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
)

status_label.pack(pady=(7, 0))

result_header = tk.Frame(shell, bg=COLOR_BG)
result_header.pack(fill="x", pady=(0, 6))

tk.Label(
    result_header,
    text="TRANSCRIPT",
    font=("Segoe UI", 10, "bold"),
    bg=COLOR_BG,
    fg=COLOR_TEXT,
).pack(side="left")

tk.Label(
    result_header,
    text="Editable",
    font=("Segoe UI", 9),
    bg=COLOR_BG,
    fg=COLOR_MUTED,
).pack(side="right")

result_frame = tk.Frame(
    shell,
    bg=COLOR_BORDER,
    padx=1,
    pady=1,
)
result_frame.pack(fill="both", expand=True)

result_scrollbar = tk.Scrollbar(
    result_frame,
    bg=COLOR_SECONDARY,
    troughcolor=COLOR_FIELD,
    activebackground=COLOR_ACCENT,
    relief="flat",
    borderwidth=0,
    highlightthickness=0,
)
result_scrollbar.pack(side="right", fill="y")

result_text = tk.Text(
    result_frame,
    wrap="word",
    font=("Segoe UI", 11),
    undo=True,
    yscrollcommand=result_scrollbar.set,
    bg=COLOR_FIELD,
    fg=COLOR_TEXT,
    insertbackground=COLOR_TEXT,
    selectbackground=COLOR_ACCENT,
    selectforeground=COLOR_TEXT,
    relief="flat",
    borderwidth=0,
    padx=14,
    pady=12,
    spacing1=2,
    spacing3=2,
)
result_text.pack(side="left", fill="both", expand=True)
result_scrollbar.config(command=result_text.yview)

action_frame = tk.Frame(shell, bg=COLOR_BG)
action_frame.pack(fill="x", pady=(12, 0))

make_action_button(
    action_frame,
    "CLEAR",
    clear_result,
    width=11,
).pack(side="left")

make_action_button(
    action_frame,
    "PASTE TO PREVIOUS APP",
    paste_result,
    accent=True,
    width=22,
).pack(side="right")

make_action_button(
    action_frame,
    "COPY",
    copy_result,
    width=12,
).pack(side="right", padx=(0, 8))

root.update()
enable_dark_title_bar(root)

our_window = user32.GetForegroundWindow()
remember_active_window()

root.protocol("WM_DELETE_WINDOW", close_program)

# Load the large model without freezing the interface.
threading.Thread(
    target=load_models,
    daemon=True
).start()

root.mainloop()
