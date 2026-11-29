"""Adds the recorded narration to main_project.py.

Recordings live in the audio folder, one file per part of the video, named
in speaking order:

    audio/01_title.wav
    audio/02_tx_rx.wav
    ...
    audio/19_outro.wav

The number prefix only keeps the folder sorted; the name after it must match
an entry in NARRATION_KEYS. Supported formats: wav, mp3, m4a, aac, flac, ogg, opus.

While a part of the video plays, its recording plays with it. If the
animation finishes first, the video holds on the last frame until the
recording ends. A part without a recording simply plays silently.
"""

import os
import re
from contextlib import contextmanager

from manim import Scene

AUDIO_DIR = "audio"
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus")

# Parts of the video, in the order they are spoken
NARRATION_KEYS = [
    "title",         # 01  title
    "tx_rx",         # 02  transmitter, receiver and the direct path
    "los_gain",      # 03  channel gain of the direct path
    "city",          # 04  city skyline appears
    "first_path",    # 05  first reflected path
    "more_paths",    # 06  paths two to six
    "all_paths",     # 07  all twenty paths
    "distance",      # 08  different distances, different phases
    "mc_setup",      # 09  phasor plot and Monte Carlo layout
    "mc_loop",       # 10  realizations one by one
    "mc_bursts",     # 11  realizations doubling up to ten thousand
    "bell",          # 12  3D Gaussian bell
    "derive_intro",  # 13  derivation heading
    "step_1",        # 14  sum of phasors
    "step_2",        # 15  central limit theorem
    "step_3",        # 16  joint Gaussian
    "step_4",        # 17  polar form
    "step_5",        # 18  Rayleigh distribution
    "outro",         # 19  closing line
]


def find_recording(key):
    """Path of the recording for this part, or None if there isn't one.

    Accepts "title.wav" as well as a number prefix such as "01_title.wav".
    """
    if not os.path.isdir(AUDIO_DIR):
        return None
    pattern = re.compile(rf"(\d+[_-])?{re.escape(key)}", re.IGNORECASE)
    for name in sorted(os.listdir(AUDIO_DIR)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in AUDIO_EXTENSIONS and pattern.fullmatch(stem):
            return os.path.join(AUDIO_DIR, name)
    return None


def audio_duration(path):
    """Length of an audio file in seconds."""
    try:
        import av  # PyAV, installed with recent Manim versions
        with av.open(path) as container:
            if container.duration:
                return container.duration / 1_000_000
            stream = container.streams.audio[0]
            return float(stream.duration * stream.time_base)
    except ImportError:
        pass
    try:
        from mutagen import File as MutagenFile
        return MutagenFile(path).info.length
    except ImportError:
        pass
    if path.lower().endswith(".wav"):
        import wave
        with wave.open(path) as w:
            return w.getnframes() / w.getframerate()
    raise RuntimeError(
        f"Cannot read the length of {path}. Install mutagen (pip install mutagen) "
        "or convert the file to WAV."
    )


class RecordingTracker:
    """Keeps track of how much of the current recording is left."""

    def __init__(self, scene, duration):
        self.scene = scene
        self.duration = duration
        self.start = scene.renderer.time

    def get_remaining_duration(self):
        elapsed = self.scene.renderer.time - self.start
        return max(self.duration - elapsed, 0.0)


class NarratedScene(Scene):
    """Scene that plays a recording alongside each part of the video."""

    def setup_narration(self):
        """Report which recordings were found before rendering starts."""
        missing = [key for key in NARRATION_KEYS if find_recording(key) is None]
        found = len(NARRATION_KEYS) - len(missing)
        print(f"[narration] {found} of {len(NARRATION_KEYS)} recordings found in '{AUDIO_DIR}'.")
        if missing:
            print(f"[narration] Playing silently: {', '.join(missing)}")

    @contextmanager
    def narrate(self, key):
        path = find_recording(key)
        if path is None:
            yield None
            return
        self.add_sound(path)
        tracker = RecordingTracker(self, audio_duration(path))
        yield tracker
        left = tracker.get_remaining_duration()
        if left > 0:
            self.wait(left)  # let the recording finish


def remaining_time(tracker, fallback=0.0):
    """Seconds left in the current recording (fallback when there is none)."""
    if tracker is None:
        return fallback
    return tracker.get_remaining_duration()
