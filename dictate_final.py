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
import math
import re
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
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

# Claude-inspired warm dark palette (easy on the eyes, low glare).
COLOR_BG = "#26241F"
COLOR_PANEL = "#302E29"
COLOR_FIELD = "#1E1C18"
COLOR_BORDER = "#48453D"
COLOR_TEXT = "#F5F2EA"
COLOR_MUTED = "#A6A296"
COLOR_ACCENT = "#D97757"
COLOR_ACCENT_HOVER = "#E6916F"
COLOR_ACCENT_SOFT = "#3A2B22"
COLOR_SUCCESS = "#8FBC8F"
COLOR_SUCCESS_SOFT = "#26302A"
COLOR_DANGER = "#DD5C4A"
COLOR_DANGER_HOVER = "#EA7562"
COLOR_SECONDARY = "#3A3733"
COLOR_SECONDARY_HOVER = "#46433D"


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
            lambda: status_label.config(text="Loading Distil-Whisper v3.5...")
        )

        whisper_model = WhisperModel(
            "distil-large-v3.5",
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
        fg=COLOR_BG
    )

    status_label.config(
        text="Ready  •  Distil-v3.5",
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

    status_label.config(text="Cleaning audio...", fg=COLOR_ACCENT)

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

        # 2) Distil-Whisper large-v3.5 on GPU
        root.after(
            0,
            lambda: status_label.config(
                text="Transcribing with batched Distil-v3.5...",
                fg=COLOR_ACCENT,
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
            lambda: status_label.config(text="Finishing transcript...", fg=COLOR_ACCENT)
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
    print(f"Batched Distil-v3.5: {whisper_time:.2f} seconds")
    print(f"Punctuation:        {punctuation_time:.2f} seconds")
    print(f"TOTAL:              {total_time:.2f} seconds")
    print()

    busy = False

    main_button.config(
        text="DICTATE",
        state="normal",
        bg=COLOR_ACCENT,
        activebackground=COLOR_ACCENT_HOVER,
        fg=COLOR_BG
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
        fg=COLOR_BG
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
        fg=COLOR_BG
    )

    status_label.config(text="Error", fg=COLOR_DANGER)

    messagebox.showerror(
        "Local Dictate - Distil-v3.5 error",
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
# Drawing helpers - rounded shapes, gradients, pills
# ---------------------------------------------------------

def create_rounded_rect(canvas, x1, y1, x2, y2, radius=16, **kwargs):
    points = [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def blend_color(canvas, color_a, color_b, t):
    ra, ga, ba = canvas.winfo_rgb(color_a)
    rb, gb, bb = canvas.winfo_rgb(color_b)
    r = int(ra + (rb - ra) * t) >> 8
    g = int(ga + (gb - ga) * t) >> 8
    b = int(ba + (bb - ba) * t) >> 8
    return f"#{r:02x}{g:02x}{b:02x}"


def draw_horizontal_gradient(canvas, width, height, color_left, color_right):
    canvas.delete("all")
    if width <= 1:
        return
    steps = max(int(width), 1)
    for i in range(steps):
        t = i / max(steps - 1, 1)
        canvas.create_line(
            i, 0, i, height,
            fill=blend_color(canvas, color_left, color_right, t)
        )


class RoundedButton(tk.Canvas):
    """A pill-shaped button drawn on a canvas, API-compatible enough with
    tk.Button (.config / .cget) to drop in for the controls below."""

    def __init__(
        self,
        parent,
        text,
        command=None,
        width=150,
        height=44,
        radius=14,
        bg=COLOR_ACCENT,
        fg=COLOR_BG,
        hover_bg=None,
        font=("Segoe UI", 10, "bold"),
        state="normal",
    ):
        parent_bg = parent.cget("bg")
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )

        self._command = command
        self._text = text
        self._fill = bg
        self._hover_fill = hover_bg or bg
        self._fg = fg
        self._font = font
        self._radius = radius
        self._width = width
        self._height = height
        self._state = state
        self._hovering = False

        self._redraw()

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _redraw(self):
        self.delete("all")

        if self._state != "normal":
            fill = self._fill
            text_fill = COLOR_MUTED
        elif self._hovering:
            fill = self._hover_fill
            text_fill = self._fg
        else:
            fill = self._fill
            text_fill = self._fg

        create_rounded_rect(
            self, 1, 1, self._width - 1, self._height - 1,
            radius=self._radius, fill=fill, outline=""
        )
        self.create_text(
            self._width / 2, self._height / 2,
            text=self._text, fill=text_fill, font=self._font
        )

    def _on_enter(self, _event):
        if self._state != "normal":
            return
        self._hovering = True
        self._redraw()

    def _on_leave(self, _event):
        self._hovering = False
        self._redraw()

    def _on_click(self, _event):
        if self._state != "normal" or self._command is None:
            return
        self._command()

    def config(self, **kwargs):
        if "text" in kwargs:
            self._text = kwargs.pop("text")
        if "bg" in kwargs:
            self._fill = kwargs.pop("bg")
        if "activebackground" in kwargs:
            self._hover_fill = kwargs.pop("activebackground")
        if "fg" in kwargs:
            self._fg = kwargs.pop("fg")
        if "state" in kwargs:
            self._state = kwargs.pop("state")
            try:
                self.configure(cursor="hand2" if self._state == "normal" else "arrow")
            except tk.TclError:
                pass
        self._redraw()

    configure = config

    def cget(self, key):
        if key == "state":
            return self._state
        if key == "text":
            return self._text
        if key == "bg":
            return self._fill
        return super().cget(key)


def make_pill(parent, text, fill, fg, font=("Segoe UI", 8, "bold"), padx=11, pady=5):
    measure_font = tkfont.Font(font=font)
    text_w = measure_font.measure(text)
    text_h = measure_font.metrics("linespace")
    w = text_w + padx * 2
    h = text_h + pady * 2

    canvas = tk.Canvas(
        parent, width=w, height=h, bg=parent.cget("bg"), highlightthickness=0
    )
    create_rounded_rect(canvas, 1, 1, w - 1, h - 1, radius=h / 2, fill=fill, outline="")
    canvas.create_text(w / 2, h / 2, text=text, fill=fg, font=font)
    return canvas


def make_card(parent, fill, border, radius=16, border_width=2):
    """A rounded-corner 'card': an outer Frame containing a background canvas
    (drawing the rounded border + fill) with a plain inner Frame placed on
    top, inset by >= radius so its square corners stay hidden inside the
    curve. Returns (outer_frame, inner_content_frame)."""

    outer = tk.Frame(parent, bg=parent.cget("bg"))
    bg_canvas = tk.Canvas(outer, bg=parent.cget("bg"), highlightthickness=0, bd=0)
    bg_canvas.pack(fill="both", expand=True)

    inner = tk.Frame(bg_canvas, bg=fill)
    inset = radius

    def redraw(_event=None):
        bg_canvas.delete("all")
        w = bg_canvas.winfo_width()
        h = bg_canvas.winfo_height()
        if w < 4 or h < 4:
            return
        create_rounded_rect(bg_canvas, 0, 0, w, h, radius=radius, fill=border, outline="")
        create_rounded_rect(
            bg_canvas, border_width, border_width, w - border_width, h - border_width,
            radius=max(radius - border_width, 2), fill=fill, outline=""
        )
        bg_canvas.create_window(
            inset, inset, anchor="nw", window=inner,
            width=max(w - 2 * inset, 1), height=max(h - 2 * inset, 1)
        )

    bg_canvas.bind("<Configure>", redraw)
    return outer, inner


# ---------------------------------------------------------
# Floating interface
# ---------------------------------------------------------

root = tk.Tk()

root.title("Local Dictate")
root.attributes("-topmost", True)
root.resizable(True, True)
root.configure(bg=COLOR_BG)

window_width = 760
window_height = 610

screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()

x = screen_width - window_width - 30
y = screen_height - window_height - 80

root.geometry(
    f"{window_width}x{window_height}+{x}+{y}"
)
root.minsize(650, 520)

# Thin accent gradient across the very top of the window.
accent_bar = tk.Canvas(root, height=3, bg=COLOR_BG, highlightthickness=0, bd=0)
accent_bar.pack(fill="x", side="top")
accent_bar.bind(
    "<Configure>",
    lambda e: draw_horizontal_gradient(
        accent_bar, e.width, e.height, COLOR_ACCENT, COLOR_ACCENT_SOFT
    ),
)

shell = tk.Frame(root, bg=COLOR_BG, padx=20, pady=16)
shell.pack(fill="both", expand=True)

header = tk.Frame(shell, bg=COLOR_BG)
header.pack(fill="x", pady=(0, 12))

brand_row = tk.Frame(header, bg=COLOR_BG)
brand_row.pack(fill="x")

tk.Label(
    brand_row,
    text="Local Dictate",
    font=("Georgia", 19, "bold"),
    bg=COLOR_BG,
    fg=COLOR_TEXT,
).pack(side="left")

tk.Label(
    brand_row,
    text="Distil Candidate",
    font=("Segoe UI", 10),
    bg=COLOR_BG,
    fg=COLOR_MUTED,
).pack(side="left", padx=(8, 0), pady=(6, 0))

make_pill(
    brand_row, "GPU  ·  PRIVATE",
    fill=COLOR_SUCCESS_SOFT, fg=COLOR_SUCCESS,
).pack(side="right", pady=(2, 0))

tk.Label(
    header,
    text="Batched Distil-Whisper v3.5  •  Everything stays on this computer",
    font=("Segoe UI", 9),
    bg=COLOR_BG,
    fg=COLOR_MUTED,
).pack(anchor="w", pady=(5, 0))

# ---- Control card -----------------------------------------------------

control_outer, control_panel = make_card(
    shell, fill=COLOR_PANEL, border=COLOR_BORDER, radius=18
)
control_outer.pack(fill="x", pady=(0, 16))
control_outer.configure(height=118)
control_outer.pack_propagate(False)

control_inner = tk.Frame(control_panel, bg=COLOR_PANEL)
control_inner.place(relx=0.5, rely=0.5, anchor="center")

main_button = RoundedButton(
    control_inner,
    text="LOADING...",
    command=toggle_recording,
    width=260,
    height=52,
    radius=26,
    bg=COLOR_SECONDARY,
    hover_bg=COLOR_SECONDARY_HOVER,
    fg=COLOR_MUTED,
    font=("Segoe UI", 12, "bold"),
    state="disabled",
)
main_button.pack()

status_row = tk.Frame(control_inner, bg=COLOR_PANEL)
status_row.pack(pady=(10, 0))

pulse_canvas = tk.Canvas(
    status_row, width=14, height=14, bg=COLOR_PANEL, highlightthickness=0
)
pulse_canvas.pack(side="left", padx=(0, 6))
pulse_dot = pulse_canvas.create_oval(4, 4, 10, 10, fill=COLOR_MUTED, outline="")

status_label = tk.Label(
    status_row,
    text="Starting...",
    font=("Segoe UI", 9),
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
)
status_label.pack(side="left")

_pulse_phase = [0.0]


def animate_pulse():
    if recording:
        _pulse_phase[0] += 0.35
        t = (math.sin(_pulse_phase[0]) + 1) / 2
        color = blend_color(pulse_canvas, COLOR_DANGER, COLOR_DANGER_HOVER, t)
        r = 3.2 + t * 1.6
        pulse_canvas.coords(pulse_dot, 7 - r, 7 - r, 7 + r, 7 + r)
        pulse_canvas.itemconfig(pulse_dot, fill=color)
    else:
        _pulse_phase[0] = 0.0
        pulse_canvas.coords(pulse_dot, 4, 4, 10, 10)
        pulse_canvas.itemconfig(pulse_dot, fill=COLOR_MUTED)

    root.after(70, animate_pulse)


# ---- Transcript card ---------------------------------------------------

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

result_outer, result_inner = make_card(
    shell, fill=COLOR_FIELD, border=COLOR_BORDER, radius=18, border_width=2
)
result_outer.pack(fill="both", expand=True)

result_scrollbar = tk.Scrollbar(
    result_inner,
    bg=COLOR_SECONDARY,
    troughcolor=COLOR_FIELD,
    activebackground=COLOR_ACCENT,
    relief="flat",
    borderwidth=0,
    highlightthickness=0,
)
result_scrollbar.pack(side="right", fill="y")

result_text = tk.Text(
    result_inner,
    wrap="word",
    font=("Segoe UI", 11),
    undo=True,
    yscrollcommand=result_scrollbar.set,
    bg=COLOR_FIELD,
    fg=COLOR_TEXT,
    insertbackground=COLOR_ACCENT,
    selectbackground=COLOR_ACCENT,
    selectforeground=COLOR_BG,
    relief="flat",
    borderwidth=0,
    highlightthickness=1,
    highlightbackground=COLOR_FIELD,
    highlightcolor=COLOR_ACCENT,
    padx=6,
    pady=6,
    spacing1=2,
    spacing3=2,
)
result_text.pack(side="left", fill="both", expand=True)
result_scrollbar.config(command=result_text.yview)

# ---- Action row ---------------------------------------------------------

action_frame = tk.Frame(shell, bg=COLOR_BG)
action_frame.pack(fill="x", pady=(14, 0))

RoundedButton(
    action_frame,
    text="CLEAR",
    command=clear_result,
    width=100,
    height=38,
    radius=19,
    bg=COLOR_SECONDARY,
    hover_bg=COLOR_SECONDARY_HOVER,
    fg=COLOR_TEXT,
    font=("Segoe UI", 9, "bold"),
).pack(side="left")

RoundedButton(
    action_frame,
    text="PASTE TO PREVIOUS APP",
    command=paste_result,
    width=220,
    height=38,
    radius=19,
    bg=COLOR_ACCENT,
    hover_bg=COLOR_ACCENT_HOVER,
    fg=COLOR_BG,
    font=("Segoe UI", 9, "bold"),
).pack(side="right")

RoundedButton(
    action_frame,
    text="COPY",
    command=copy_result,
    width=110,
    height=38,
    radius=19,
    bg=COLOR_SECONDARY,
    hover_bg=COLOR_SECONDARY_HOVER,
    fg=COLOR_TEXT,
    font=("Segoe UI", 9, "bold"),
).pack(side="right", padx=(0, 8))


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


root.update()
enable_dark_title_bar(root)

our_window = user32.GetForegroundWindow()
remember_active_window()
animate_pulse()

root.protocol("WM_DELETE_WINDOW", close_program)

# Load the large model without freezing the interface.
threading.Thread(
    target=load_models,
    daemon=True
).start()

root.mainloop()
