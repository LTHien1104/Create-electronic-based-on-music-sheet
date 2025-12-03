import sys
import time
import wave
import numpy as np

# ---------- audio playback: sounddevice ----------
try:
    import sounddevice as sd
    HAS_SD = True
except ImportError:
    HAS_SD = False

# ---------- Qt + Matplotlib ----------
from PyQt5 import QtWidgets, QtCore
from PyQt5.QtWidgets import QStyle
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ================== AUDIO CONFIG ==================
SAMPLE_RATE = 44100
DEFAULT_OCTAVE = 4
DEFAULT_BPM = 120

# ================== NOTE UTILS ==================
NOTE_SEMITONES = {
    "C": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11,
}


def note_to_freq(note: str, default_octave: int = DEFAULT_OCTAVE):
    """'C4' -> 261.6 Hz, 'R' -> None."""
    note = note.strip().upper()
    if note in ["R", "REST"]:
        return None

    name = ""
    octave_str = ""
    for ch in note:
        if ch.isdigit():
            octave_str += ch
        else:
            name += ch

    if name not in NOTE_SEMITONES:
        if len(name) == 1 and name in "ABCDEFG":
            semitone = NOTE_SEMITONES[name]
        else:
            semitone = NOTE_SEMITONES["C"]
    else:
        semitone = NOTE_SEMITONES[name]

    octave = int(octave_str) if octave_str else default_octave
    midi_number = 12 * (octave + 1) + semitone
    return 440.0 * 2 ** ((midi_number - 69) / 12.0)


def parse_token(token: str, default_octave: int = DEFAULT_OCTAVE):
    """NOTE[:beats] -> (freq, beats)."""
    token = token.strip()
    if not token:
        return None, 0.0

    if ":" in token:
        note_part, beat_part = token.split(":", 1)
        try:
            beats = float(beat_part)
        except ValueError:
            beats = 1.0
    else:
        note_part = token
        beats = 1.0

    freq = note_to_freq(note_part, default_octave)
    return freq, beats


def parse_script_text(text: str, default_octave: int = DEFAULT_OCTAVE):
    tokens = text.replace("\n", " ").split()
    notes = []
    for tok in tokens:
        freq, beats = parse_token(tok, default_octave)
        if beats > 0:
            notes.append((freq, beats))
    return notes


# ================== SYNTH ENGINE ==================
def adsr_envelope(t, attack, decay, sustain_level, release):
    duration = t[-1] if len(t) else 0.0
    env = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < attack:  # Attack
            env[i] = ti / attack if attack > 0 else 1.0
        elif ti < attack + decay:  # Decay
            td = ti - attack
            env[i] = 1.0 - (1.0 - sustain_level) * (td / decay) if decay > 0 else sustain_level
        elif ti < duration - release:  # Sustain
            env[i] = sustain_level
        else:  # Release
            tr = ti - (duration - release)
            env[i] = sustain_level * max(0.0, 1.0 - tr / release) if release > 0 else 0.0
    return env


def synth_note(freq, duration_sec, instrument="piano", volume=0.8, sample_rate=SAMPLE_RATE):
    """Sinh 1 note với ADSR, giảm gain để đỡ rè."""
    n_samples = max(1, int(duration_sec * sample_rate))
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)

    if freq is None:
        return np.zeros(n_samples, dtype=np.float32)

    if instrument == "piano":
        base = np.sin(2 * np.pi * freq * t)
        harm = 0.25 * np.sin(2 * np.pi * 2 * freq * t)
        raw = base + harm
        env = adsr_envelope(t, 0.01, 0.2, 0.5, 0.2)

    elif instrument == "guitar":
        base = 2 * np.abs(2 * ((freq * t) % 1) - 1) - 1
        harm = 0.15 * np.sin(2 * np.pi * 3 * freq * t)
        raw = base + harm
        env = adsr_envelope(t, 0.005, 0.25, 0.35, 0.3)

    elif instrument == "violin":
        base = 2 * ((freq * t) % 1) - 1
        harm = 0.3 * np.sin(2 * np.pi * 2 * freq * t)
        raw = base + harm
        env = adsr_envelope(t, 0.1, 0.3, 0.8, 0.3)

    elif instrument == "flute":
        base = np.sin(2 * np.pi * freq * t)
        harm = 0.1 * np.sin(2 * np.pi * 2 * freq * t + np.pi / 4)
        raw = base + harm
        env = adsr_envelope(t, 0.08, 0.2, 0.7, 0.3)

    elif instrument == "drum":
        noise = np.random.randn(n_samples)
        raw = noise
        env = adsr_envelope(t, 0.001, 0.1, 0.0, 0.08)

    elif instrument == "synth_pad":
        base = np.sin(2 * np.pi * freq * t)
        harm1 = 0.35 * np.sin(2 * np.pi * (freq * 0.5) * t)
        harm2 = 0.2 * np.sin(2 * np.pi * (freq * 1.5) * t)
        raw = base + harm1 + harm2
        env = adsr_envelope(t, 0.2, 0.5, 0.85, 0.8)

    else:
        raw = np.sin(2 * np.pi * freq * t)
        env = adsr_envelope(t, 0.01, 0.1, 0.7, 0.2)

    wave_data = raw * env * volume
    return wave_data.astype(np.float32)


def apply_echo(audio, sample_rate=SAMPLE_RATE, delay_ms=300, decay=0.35):
    if len(audio) == 0:
        return audio
    delay_samples = int(sample_rate * delay_ms / 1000)
    if delay_samples <= 0:
        return audio
    echo = np.zeros_like(audio)
    echo[delay_samples:] = audio[:-delay_samples]
    return audio + decay * echo


def apply_reverb(audio, sample_rate=SAMPLE_RATE):
    out = audio.copy()
    for d_ms, dec in [(80, 0.4), (140, 0.3), (220, 0.25)]:
        out = out + apply_echo(audio, sample_rate, d_ms, dec)
    return out * 0.6


def synth_sequence(notes, bpm=DEFAULT_BPM, instrument="piano",
                   volume=0.8, add_echo=False, add_reverb=False,
                   sample_rate=SAMPLE_RATE):
    """Render cả sequence -> audio numpy float32 [-1,1]."""
    if bpm <= 0:
        bpm = DEFAULT_BPM
    beat_sec = 60.0 / bpm

    chunks = []
    for freq, beats in notes:
        dur = max(0.01, beats * beat_sec)
        chunks.append(synth_note(freq, dur, instrument, volume, sample_rate))

    if not chunks:
        return np.zeros(1, dtype=np.float32)

    audio = np.concatenate(chunks)

    if add_echo:
        audio = apply_echo(audio, sample_rate)
    if add_reverb:
        audio = apply_reverb(audio, sample_rate)

    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.7

    return audio.astype(np.float32)


def save_wav(filename, audio, sample_rate=SAMPLE_RATE):
    audio_int16 = (audio * 32767).astype(np.int16)
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


# ================== VISUALIZATIONS ==================
class WaveformCanvas(FigureCanvas):
    """Waveform realtime: vẽ đối xứng kiểu Audacity, màu cam."""

    def __init__(self, parent=None):
        fig = Figure(facecolor="#101018")
        super().__init__(fig)
        self.setParent(parent)
        self.axes = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.18)

        self.full_t = None
        self.full_y = None
        self.total_duration = 0.0
        self.line_up = None
        self.line_dn = None

        self.init_axes()

    def init_axes(self):
        self.axes.clear()
        self.axes.set_facecolor("#141821")
        self.axes.set_title("Waveform", color="#ffffff")
        self.axes.set_xlabel("Time (s)")
        self.axes.set_ylabel("Amplitude")
        for spine in self.axes.spines.values():
            spine.set_color("#888888")
        self.axes.tick_params(colors="#bbbbbb")
        self.axes.grid(True, color="#2a2f3a", alpha=0.7, linestyle="--", linewidth=0.5)

        self.line_up, = self.axes.plot([], [], color="#ffb347", linewidth=1.2)
        self.line_dn, = self.axes.plot([], [], color="#ffb347", linewidth=1.2)
        self.draw()

    def set_audio(self, audio, sample_rate=SAMPLE_RATE):
        n = len(audio)
        if n == 0:
            self.full_t = None
            self.full_y = None
            self.total_duration = 0.0
            self.init_axes()
            return

        t = np.arange(n, dtype=np.float32) / sample_rate
        max_points = 8000
        if n > max_points:
            step = n // max_points
            t_ds = t[::step]
            y_ds = audio[::step]
        else:
            t_ds = t
            y_ds = audio

        self.full_t = t_ds
        self.full_y = y_ds
        self.total_duration = float(t_ds[-1])

        self.axes.clear()
        self.axes.set_facecolor("#141821")
        self.axes.set_title("Waveform", color="#ffffff")
        self.axes.set_xlabel("Time (s)")
        self.axes.set_ylabel("Amplitude")
        self.axes.set_xlim(0, self.total_duration if self.total_duration > 0 else 1)
        self.axes.set_ylim(-1.05, 1.05)
        for spine in self.axes.spines.values():
            spine.set_color("#888888")
        self.axes.tick_params(colors="#bbbbbb")
        self.axes.grid(True, color="#2a2f3a", alpha=0.7, linestyle="--", linewidth=0.5)

        self.line_up, = self.axes.plot([], [], color="#ffb347", linewidth=1.2)
        self.line_dn, = self.axes.plot([], [], color="#ffb347", linewidth=1.2)
        self.axes.axhline(0, color="#777777", linewidth=0.6, alpha=0.7)
        self.draw()

    def update_progress(self, current_time):
        if self.full_t is None or self.line_up is None:
            return
        ct = max(0.0, min(self.total_duration, current_time))
        mask = self.full_t <= ct
        t = self.full_t[mask]
        y = self.full_y[mask]
        self.line_up.set_data(t, y)
        self.line_dn.set_data(t, -y)
        self.draw_idle()


class SpectrogramCanvas(FigureCanvas):
    """Spectrogram màu, có vạch thời gian."""

    def __init__(self, parent=None):
        fig = Figure(facecolor="#101018")
        super().__init__(fig)
        self.setParent(parent)
        self.axes = self.figure.add_subplot(111)
        # căn giống waveform
        self.figure.subplots_adjust(left=0.12, right=0.97, top=0.9, bottom=0.15)

        self.total_duration = 0.0
        self.cursor_line = None
        self._cbar = None

        self.init_axes()

    def init_axes(self):
        """Reset trục spectrogram, xoá colorbar nếu có (an toàn)."""
        self.axes.clear()
        self.axes.set_facecolor("#101018")
        self.axes.set_title("Spectrogram", color="#ffffff")
        self.axes.set_xlabel("Time (s)")
        self.axes.set_ylabel("Frequency (Hz)")
        for spine in self.axes.spines.values():
            spine.set_color("#888888")
        self.axes.tick_params(colors="#bbbbbb")

        # remove colorbar an toàn
        if self._cbar is not None:
            try:
                if getattr(self._cbar, "ax", None) is not None:
                    self._cbar.remove()
            except Exception:
                pass
            self._cbar = None

        self.cursor_line = None
        self.draw_idle()

    def set_spectrogram(self, audio, sample_rate=SAMPLE_RATE, high_detail=False):
        n = len(audio)
        if n < 1024:
            self.init_axes()
            return

        # remove colorbar cũ an toàn
        if self._cbar is not None:
            try:
                if getattr(self._cbar, "ax", None) is not None:
                    self._cbar.remove()
            except Exception:
                pass
            self._cbar = None

        n_fft = 2048 if high_detail else 1024
        hop = 128 if high_detail else 256
        window = np.hanning(n_fft).astype(np.float32)

        frames = []
        for start in range(0, n - n_fft, hop):
            frames.append(audio[start:start + n_fft] * window)
        if not frames:
            self.init_axes()
            return

        frames = np.stack(frames, axis=0)
        spec = np.abs(np.fft.rfft(frames, axis=1).T)
        spec_db = 20 * np.log10(spec + 1e-6)

        times = np.arange(spec_db.shape[1]) * hop / sample_rate
        freqs = np.fft.rfftfreq(n_fft, d=1 / sample_rate)

        self.axes.clear()
        self.axes.set_facecolor("#101018")
        im = self.axes.imshow(
            spec_db,
            origin="lower",
            aspect="auto",
            extent=[times[0], times[-1], freqs[0], freqs[-1]],
            cmap="magma",
        )

        self._cbar = self.figure.colorbar(im, ax=self.axes, pad=0.02, fraction=0.05)
        self.axes.set_title("Spectrogram", color="#ffffff")
        self.axes.set_xlabel("Time (s)")
        self.axes.set_ylabel("Frequency (Hz)")
        for spine in self.axes.spines.values():
            spine.set_color("#888888")
        self.axes.tick_params(colors="#bbbbbb")

        self.total_duration = float(times[-1])
        self.cursor_line = self.axes.axvline(0, color="#00e5ff", linewidth=1.0)
        self.draw_idle()

    def update_cursor(self, current_time):
        if self.cursor_line is None:
            return
        ct = max(0.0, min(self.total_duration, current_time))
        self.cursor_line.set_xdata([ct, ct])
        self.draw_idle()


# ================== MAIN WINDOW ==================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Electronic Music Sheet Generator")
        self.setMinimumSize(1250, 700)

        # state
        self.audio_last = None
        self.audio_total_dur = 0.0
        self.play_state = "stopped"      # "playing", "paused", "stopped"
        self.play_start_sample = 0
        self.play_start_time = 0.0
        self.slider_is_dragging = False
        self.spec_high_detail = False

        # timer cho realtime waveform / spectrogram / meter
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(40)       # ~25 fps
        self.timer.timeout.connect(self.on_timer)

        self.init_ui()
        self.apply_style()
        self.create_menus()

    # ---------- UI ----------
    def init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        # -------- LEFT: script + settings + transport --------
        left_panel = QtWidgets.QVBoxLayout()

        script_label = QtWidgets.QLabel("Music Script:")
        self.script_edit = QtWidgets.QPlainTextEdit()
        self.script_edit.setTabChangesFocus(True)
        self.script_edit.setPlainText("")  # không có ví dụ sẵn

        btn_script_row = QtWidgets.QHBoxLayout()
        self.btn_load_script = QtWidgets.QPushButton("Load .txt")
        self.btn_save_script = QtWidgets.QPushButton("Save .txt")
        btn_script_row.addWidget(self.btn_load_script)
        btn_script_row.addWidget(self.btn_save_script)

        left_panel.addWidget(script_label)
        left_panel.addWidget(self.script_edit, stretch=1)
        left_panel.addLayout(btn_script_row)

        # Synth settings
        settings_group = QtWidgets.QGroupBox("Synth Settings")
        settings_group.setObjectName("SynthGroup")
        form = QtWidgets.QFormLayout()

        self.instrument_combo = QtWidgets.QComboBox()
        self.instrument_combo.addItems(
            ["piano", "guitar", "violin", "flute", "drum", "synth_pad"]
        )

        self.bpm_spin = QtWidgets.QSpinBox()
        self.bpm_spin.setRange(40, 260)
        self.bpm_spin.setValue(DEFAULT_BPM)

        self.volume_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.volume_slider.setRange(10, 100)
        self.volume_slider.setValue(75)

        self.echo_check = QtWidgets.QCheckBox("Echo")
        self.reverb_check = QtWidgets.QCheckBox("Reverb")

        fx_layout = QtWidgets.QHBoxLayout()
        fx_layout.addWidget(self.echo_check)
        fx_layout.addWidget(self.reverb_check)

        form.addRow("Instrument:", self.instrument_combo)
        form.addRow("Tempo (BPM):", self.bpm_spin)
        form.addRow("Volume:", self.volume_slider)
        form.addRow("FX:", fx_layout)
        settings_group.setLayout(form)
        left_panel.addWidget(settings_group)

        # Output path
        left_panel.addWidget(QtWidgets.QLabel("Output WAV file:"))
        out_layout = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_browse_btn = QtWidgets.QPushButton("Browse...")
        out_layout.addWidget(self.output_edit)
        out_layout.addWidget(self.output_browse_btn)
        left_panel.addLayout(out_layout)

        # Transport
        playback_group = QtWidgets.QGroupBox("Transport")
        playback_group.setObjectName("TransportGroup")
        pb_layout = QtWidgets.QVBoxLayout()

        row_btns = QtWidgets.QHBoxLayout()
        self.btn_rew = QtWidgets.QPushButton()
        self.btn_play = QtWidgets.QPushButton()
        self.btn_pause = QtWidgets.QPushButton()
        self.btn_stop = QtWidgets.QPushButton()
        self.btn_ff = QtWidgets.QPushButton()
        row_btns.addWidget(self.btn_rew)
        row_btns.addWidget(self.btn_play)
        row_btns.addWidget(self.btn_pause)
        row_btns.addWidget(self.btn_stop)
        row_btns.addWidget(self.btn_ff)

        self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.seek_slider.setRange(0, 1000)
        self.seek_slider.setValue(0)

        row_bottom = QtWidgets.QHBoxLayout()
        self.loop_check = QtWidgets.QCheckBox("Loop")
        self.time_label = QtWidgets.QLabel("00:00 / 00:00")
        self.time_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        row_bottom.addWidget(self.loop_check)
        row_bottom.addWidget(self.time_label)

        pb_layout.addLayout(row_btns)
        pb_layout.addWidget(self.seek_slider)
        pb_layout.addLayout(row_bottom)
        playback_group.setLayout(pb_layout)
        left_panel.addWidget(playback_group)

        # Render / Export
        bottom_row = QtWidgets.QHBoxLayout()
        self.btn_render_play = QtWidgets.QPushButton("Render & Play")
        self.btn_export = QtWidgets.QPushButton("Export WAV")
        bottom_row.addWidget(self.btn_render_play)
        bottom_row.addWidget(self.btn_export)
        left_panel.addLayout(bottom_row)

        main_layout.addLayout(left_panel, stretch=2)

        # -------- CENTER: waveform + spectrogram --------
        center_panel = QtWidgets.QVBoxLayout()
        self.wave_canvas = WaveformCanvas(self)
        self.spec_canvas = SpectrogramCanvas(self)
        center_panel.addWidget(self.wave_canvas, stretch=2)
        center_panel.addWidget(self.spec_canvas, stretch=3)
        main_layout.addLayout(center_panel, stretch=4)

        # -------- RIGHT: clip library + AI tools + master level --------
        right_panel = QtWidgets.QVBoxLayout()
        right_panel.setSpacing(10)

        lib_group = QtWidgets.QGroupBox("Clip Library")
        lib_group.setObjectName("ClipGroup")
        lib_layout = QtWidgets.QVBoxLayout()
        self.loop_list = QtWidgets.QListWidget()
        self.loop_list.addItems([
            "Chill Piano Arp",
            "EDM Lead Line",
            "Trap HiHat",
            "Basic Drum Groove",
            "Simple Bassline",
        ])
        lib_layout.addWidget(self.loop_list)
        lib_group.setLayout(lib_layout)

        ai_group = QtWidgets.QGroupBox("AI Tools")
        ai_group.setObjectName("AIGroup")
        ai_layout = QtWidgets.QVBoxLayout()
        self.btn_ai_melody = QtWidgets.QPushButton("AI Melody")
        self.btn_ai_bass = QtWidgets.QPushButton("AI Bassline")
        self.btn_ai_quantize = QtWidgets.QPushButton("Quantize Durations")
        ai_layout.addWidget(self.btn_ai_melody)
        ai_layout.addWidget(self.btn_ai_bass)
        ai_layout.addWidget(self.btn_ai_quantize)
        ai_group.setLayout(ai_layout)

        level_group = QtWidgets.QGroupBox("Master Level")
        level_group.setObjectName("LevelGroup")
        lvl_layout = QtWidgets.QHBoxLayout()
        self.level_L = QtWidgets.QProgressBar()
        self.level_R = QtWidgets.QProgressBar()
        self.level_L.setOrientation(QtCore.Qt.Vertical)
        self.level_R.setOrientation(QtCore.Qt.Vertical)
        self.level_L.setRange(0, 100)
        self.level_R.setRange(0, 100)
        self.level_L.setTextVisible(False)
        self.level_R.setTextVisible(False)
        lvl_layout.addWidget(self.level_L)
        lvl_layout.addWidget(self.level_R)
        level_group.setLayout(lvl_layout)

        self.clip_group = lib_group
        self.ai_group = ai_group
        self.level_group = level_group

        # cho 3 group tự giãn đều theo chiều dọc
        for g in (self.clip_group, self.ai_group, self.level_group):
            g.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                            QtWidgets.QSizePolicy.Expanding)

        right_panel.addWidget(self.clip_group, stretch=3)
        right_panel.addWidget(self.ai_group, stretch=3)
        right_panel.addWidget(self.level_group, stretch=2)

        main_layout.addLayout(right_panel, stretch=2)

        # ---- signals ----
        self.btn_load_script.clicked.connect(self.load_script)
        self.btn_save_script.clicked.connect(self.save_script)

        self.output_browse_btn.clicked.connect(self.choose_output_file)
        self.btn_export.clicked.connect(self.generate_wav)
        self.btn_render_play.clicked.connect(self.render_and_play)

        self.btn_play.clicked.connect(self.play_clicked)
        self.btn_pause.clicked.connect(self.pause_clicked)
        self.btn_stop.clicked.connect(self.stop_clicked)
        self.btn_rew.clicked.connect(self.rew_clicked)
        self.btn_ff.clicked.connect(self.ff_clicked)

        self.seek_slider.sliderPressed.connect(self.on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self.on_slider_released)
        self.seek_slider.sliderMoved.connect(self.on_slider_moved)

        self.loop_list.itemDoubleClicked.connect(self.apply_loop_preset)
        self.btn_ai_melody.clicked.connect(self.ai_generate_melody)
        self.btn_ai_bass.clicked.connect(self.ai_generate_bassline)
        self.btn_ai_quantize.clicked.connect(self.quantize_durations)

        if not HAS_SD:
            for w in [self.btn_play, self.btn_pause, self.btn_stop,
                      self.btn_rew, self.btn_ff, self.btn_render_play]:
                w.setEnabled(False)
            self.time_label.setText("Playback disabled (install sounddevice)")

        # icons cho transport
        style = self.style()
        self.btn_play.setIcon(style.standardIcon(QStyle.SP_MediaPlay))
        self.btn_pause.setIcon(style.standardIcon(QStyle.SP_MediaPause))
        self.btn_stop.setIcon(style.standardIcon(QStyle.SP_MediaStop))
        self.btn_rew.setIcon(style.standardIcon(QStyle.SP_MediaSeekBackward))
        self.btn_ff.setIcon(style.standardIcon(QStyle.SP_MediaSeekForward))

    def apply_style(self):
        """Dark theme kiểu DAW, nhiều màu cho từng panel."""
        self.setStyleSheet("""
        QMainWindow {
            background-color: #101018;
        }
        QWidget {
            color: #f5f5f5;
            background-color: #101018;
            font-family: Segoe UI, Roboto, Arial;
            font-size: 10pt;
        }
        QPlainTextEdit, QLineEdit {
            background-color: #181c27;
            border: 1px solid #30364a;
        }
        QGroupBox {
            border: 1px solid #30364a;
            border-radius: 6px;
            margin-top: 8px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px 0 4px;
        }
        QGroupBox#ClipGroup {
            background-color: #151b26;
            border: 1px solid #3a4d6a;
        }
        QGroupBox#AIGroup {
            background-color: #1b1323;
            border: 1px solid #7c4dff;
        }
        QGroupBox#TransportGroup {
            background-color: #151b24;
            border: 1px solid #3a4d6a;
        }
        QGroupBox#LevelGroup {
            background-color: #101c14;
            border: 1px solid #43a047;
        }
        QPushButton {
            background-color: #263043;
            border: 1px solid #3d4b63;
            border-radius: 4px;
            padding: 6px 10px;
        }
        QPushButton:hover {
            background-color: #34415a;
        }
        QPushButton:pressed {
            background-color: #1c2433;
        }
        QGroupBox#AIGroup QPushButton {
            background-color: #3a264f;
            border: 1px solid #7c4dff;
        }
        QGroupBox#AIGroup QPushButton:hover {
            background-color: #4a3270;
        }
        QComboBox, QSpinBox {
            background-color: #181c27;
            border: 1px solid #30364a;
        }
        QSlider::groove:horizontal {
            height: 6px;
            background: #30364a;
        }
        QSlider::handle:horizontal {
            background: #f5a623;
            width: 12px;
            margin: -4px 0;
            border-radius: 3px;
        }
        QCheckBox {
            spacing: 4px;
        }
        QProgressBar {
            background-color: #1a2520;
            border: 1px solid #43a047;
        }
        QProgressBar::chunk {
            background-color: #66bb6a;
        }
        """)

    def create_menus(self):
        """Menu: File / Edit / View / Options / AI / Help."""
        menubar = self.menuBar()

        # ----- File -----
        file_menu = menubar.addMenu("&File")
        act_open = QtWidgets.QAction("Open Script...", self)
        act_save = QtWidgets.QAction("Save Script As...", self)
        act_export = QtWidgets.QAction("Export WAV...", self)
        act_exit = QtWidgets.QAction("Exit", self)

        act_open.triggered.connect(self.load_script)
        act_save.triggered.connect(self.save_script)
        act_export.triggered.connect(self.generate_wav)
        act_exit.triggered.connect(self.close)

        file_menu.addAction(act_open)
        file_menu.addAction(act_save)
        file_menu.addSeparator()
        file_menu.addAction(act_export)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        # ----- Edit -----
        edit_menu = menubar.addMenu("&Edit")
        act_clear_script = QtWidgets.QAction("Clear Script", self)
        act_copy = QtWidgets.QAction("Copy Script", self)
        act_paste = QtWidgets.QAction("Paste", self)
        act_clear_plots = QtWidgets.QAction("Clear Waveform/Spectrogram", self)

        act_clear_script.triggered.connect(self.script_edit.clear)
        act_copy.triggered.connect(self.script_edit.copy)
        act_paste.triggered.connect(self.script_edit.paste)
        act_clear_plots.triggered.connect(self.clear_plots)

        edit_menu.addAction(act_clear_script)
        edit_menu.addSeparator()
        edit_menu.addAction(act_copy)
        edit_menu.addAction(act_paste)
        edit_menu.addSeparator()
        edit_menu.addAction(act_clear_plots)

        # ----- View -----
        view_menu = menubar.addMenu("&View")
        self.act_view_spec = QtWidgets.QAction("Show Spectrogram", self)
        self.act_view_spec.setCheckable(True)
        self.act_view_spec.setChecked(True)
        self.act_view_spec.triggered.connect(self.toggle_spectrogram)

        self.act_view_clip = QtWidgets.QAction("Show Clip/AI Panel", self)
        self.act_view_clip.setCheckable(True)
        self.act_view_clip.setChecked(True)
        self.act_view_clip.triggered.connect(self.toggle_clip_library)

        view_menu.addAction(self.act_view_spec)
        view_menu.addAction(self.act_view_clip)

        # ----- Options -----
        opt_menu = menubar.addMenu("&Options")
        self.act_spec_detail = QtWidgets.QAction("High-detail Spectrogram", self)
        self.act_spec_detail.setCheckable(True)
        self.act_spec_detail.setChecked(False)
        self.act_spec_detail.triggered.connect(self.toggle_spec_detail)
        opt_menu.addAction(self.act_spec_detail)

        # ----- AI (menu) -----
        ai_menu = menubar.addMenu("&AI")
        act_ai_melody = QtWidgets.QAction("AI Melody", self)
        act_ai_bass = QtWidgets.QAction("AI Bassline", self)
        act_ai_quant = QtWidgets.QAction("Quantize Durations", self)

        act_ai_melody.triggered.connect(self.ai_generate_melody)
        act_ai_bass.triggered.connect(self.ai_generate_bassline)
        act_ai_quant.triggered.connect(self.quantize_durations)

        ai_menu.addAction(act_ai_melody)
        ai_menu.addAction(act_ai_bass)
        ai_menu.addAction(act_ai_quant)

        # ----- Help -----
        help_menu = menubar.addMenu("&Help")
        act_about = QtWidgets.QAction("About / Usage", self)
        act_about.triggered.connect(self.show_help)
        help_menu.addAction(act_about)

    # ---------- View / Options handlers ----------
    def toggle_spectrogram(self, checked):
        self.spec_canvas.setVisible(checked)

    def toggle_clip_library(self, checked):
        self.clip_group.setVisible(checked)
        self.ai_group.setVisible(checked)
        self.level_group.setVisible(checked)

    def toggle_spec_detail(self, checked):
        self.spec_high_detail = checked
        if self.audio_last is not None:
            self.spec_canvas.set_spectrogram(
                self.audio_last, SAMPLE_RATE, high_detail=self.spec_high_detail
            )

    def show_help(self):
        QtWidgets.QMessageBox.information(
            self,
            "Usage",
            "• Script dạng: NOTE hoặc NOTE:beats. Ví dụ: C4 D4 E4 F4, C4:0.5 D4:1.\n"
            "• R hoặc REST = nốt nghỉ (ví dụ: R:0.5).\n"
            "• Chọn nhạc cụ, tempo, FX (Echo/Reverb).\n"
            "• Render & Play để nghe, Export WAV để lưu.\n"
            "• Waveform & Spectrogram chạy theo thời gian như DAW.\n"
            "• AI Tools: tự sinh melody, bassline, quantize độ dài.\n"
            "• Edit → Clear Waveform/Spectrogram để xoá các đồ thị hiển thị.",
        )

    # ---------- logic helpers ----------
    def get_notes_from_editor(self):
        text = self.script_edit.toPlainText()
        return parse_script_text(text, DEFAULT_OCTAVE)

    def build_audio(self):
        notes = self.get_notes_from_editor()
        if not notes:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "Script trống hoặc không parse được nốt nào.")
            return None

        bpm = self.bpm_spin.value()
        instrument = self.instrument_combo.currentText()
        volume = self.volume_slider.value() / 100.0
        add_echo = self.echo_check.isChecked()
        add_reverb = self.reverb_check.isChecked()

        audio = synth_sequence(
            notes, bpm=bpm, instrument=instrument, volume=volume,
            add_echo=add_echo, add_reverb=add_reverb, sample_rate=SAMPLE_RATE
        )

        self.audio_last = audio
        self.audio_total_dur = len(audio) / SAMPLE_RATE
        self.wave_canvas.set_audio(audio, SAMPLE_RATE)
        self.spec_canvas.set_spectrogram(
            audio, SAMPLE_RATE, high_detail=self.spec_high_detail
        )
        self.update_time_label(0.0)
        self.seek_slider.setValue(0)
        self.level_L.setValue(0)
        self.level_R.setValue(0)
        return audio

    def update_time_label(self, cur_time):
        total = self.audio_total_dur

        def fmt(t):
            m = int(t) // 60
            s = int(t) % 60
            return f"{m:02d}:{s:02d}"

        self.time_label.setText(f"{fmt(cur_time)} / {fmt(total)}")

        if not self.slider_is_dragging and total > 0:
            value = int(cur_time / total * 1000)
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(max(0, min(1000, value)))
            self.seek_slider.blockSignals(False)

    # ---------- CLEAR PLOTS ----------
    def clear_plots(self):
        """
        Xoá waveform và spectrogram, reset thời gian & level meter.
        """
        # dừng playback nếu đang phát
        if HAS_SD:
            sd.stop()
        self.timer.stop()
        self.play_state = "stopped"
        self.play_start_sample = 0
        self.audio_total_dur = 0.0

        # reset canvas
        self.wave_canvas.init_axes()
        self.spec_canvas.init_axes()

        # reset UI liên quan thời gian / level
        self.seek_slider.setValue(0)
        self.time_label.setText("00:00 / 00:00")
        self.level_L.setValue(0)
        self.level_R.setValue(0)

    # ---------- file IO ----------
    def load_script(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Chọn file script .txt", "", "Text Files (*.txt);;All Files (*)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.script_edit.setPlainText(f.read())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error",
                                           f"Không đọc được file:\n{e}")

    def save_script(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Lưu script .txt", "", "Text Files (*.txt);;All Files (*)"
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.script_edit.toPlainText())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error",
                                           f"Không lưu được file:\n{e}")

    def choose_output_file(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Chọn file WAV output", "output.wav",
            "WAV Files (*.wav);;All Files (*)"
        )
        if path:
            if not path.lower().endswith(".wav"):
                path += ".wav"
            self.output_edit.setText(path)

    def generate_wav(self):
        if self.audio_last is None:
            audio = self.build_audio()
            if audio is None:
                return
        else:
            audio = self.audio_last

        out_path = self.output_edit.text().strip()
        if not out_path:
            self.choose_output_file()
            out_path = self.output_edit.text().strip()
            if not out_path:
                return

        try:
            save_wav(out_path, audio, SAMPLE_RATE)
            QtWidgets.QMessageBox.information(
                self, "Success", f"Đã tạo file WAV:\n{out_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Error", f"Lỗi khi lưu WAV:\n{e}")

    # ---------- playback ----------
    def render_and_play(self):
        if not HAS_SD:
            return
        audio = self.build_audio()
        if audio is None:
            return
        self.play_from(0)

    def play_from(self, start_sample):
        if not HAS_SD:
            return
        if self.audio_last is None:
            audio = self.build_audio()
            if audio is None:
                return

        start_sample = max(0, min(len(self.audio_last) - 1, start_sample))
        sd.stop()
        sd.play(self.audio_last[start_sample:], SAMPLE_RATE)
        self.play_state = "playing"
        self.play_start_sample = start_sample
        self.play_start_time = time.monotonic()
        self.timer.start()

    def play_clicked(self):
        if not HAS_SD:
            return
        if self.audio_last is None:
            audio = self.build_audio()
            if audio is None:
                return
        if self.play_state == "paused":
            self.play_from(self.play_start_sample)
        else:
            self.play_from(0)

    def pause_clicked(self):
        if not HAS_SD or self.play_state != "playing":
            return
        elapsed = time.monotonic() - self.play_start_time
        advanced = int(elapsed * SAMPLE_RATE)
        self.play_start_sample = min(
            len(self.audio_last) - 1, self.play_start_sample + advanced
        )
        sd.stop()
        self.play_state = "paused"
        self.timer.stop()
        self.level_L.setValue(0)
        self.level_R.setValue(0)

    def stop_clicked(self):
        if HAS_SD:
            sd.stop()
        self.play_state = "stopped"
        self.play_start_sample = 0
        self.timer.stop()
        self.wave_canvas.update_progress(0.0)
        self.spec_canvas.update_cursor(0.0)
        self.update_time_label(0.0)
        self.level_L.setValue(0)
        self.level_R.setValue(0)

    def rew_clicked(self):
        if self.audio_last is None:
            return
        cur = self.current_play_time()
        new_time = max(0.0, cur - 5.0)
        new_sample = int(new_time * SAMPLE_RATE)
        if self.play_state == "playing":
            self.play_from(new_sample)
        else:
            self.play_start_sample = new_sample
            self.wave_canvas.update_progress(new_time)
            self.spec_canvas.update_cursor(new_time)
            self.update_time_label(new_time)

    def ff_clicked(self):
        if self.audio_last is None:
            return
        cur = self.current_play_time()
        new_time = min(self.audio_total_dur, cur + 5.0)
        new_sample = int(new_time * SAMPLE_RATE)
        if self.play_state == "playing":
            self.play_from(new_sample)
        else:
            self.play_start_sample = new_sample
            self.wave_canvas.update_progress(new_time)
            self.spec_canvas.update_cursor(new_time)
            self.update_time_label(new_time)

    def current_play_time(self):
        if self.audio_last is None:
            return 0.0
        if self.play_state == "playing":
            elapsed = time.monotonic() - self.play_start_time
            cur = self.play_start_sample / SAMPLE_RATE + elapsed
        else:
            cur = self.play_start_sample / SAMPLE_RATE
        return max(0.0, min(self.audio_total_dur, cur))

    def _update_master_level(self, cur_time):
        """Tính RMS quanh thời điểm hiện tại và update meter."""
        if self.audio_last is None or self.audio_total_dur <= 0:
            self.level_L.setValue(0)
            self.level_R.setValue(0)
            return
        center = int(cur_time * SAMPLE_RATE)
        win = 2048
        start = max(0, center - win)
        end = min(len(self.audio_last), center + win)
        if end <= start:
            level = 0.0
        else:
            seg = self.audio_last[start:end]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            level = min(1.0, rms * 4.0)  # scale cho dễ nhìn
        val = int(level * 100)
        self.level_L.setValue(val)
        self.level_R.setValue(val)

    def on_timer(self):
        if self.audio_last is None or self.play_state != "playing":
            self.timer.stop()
            self.level_L.setValue(0)
            self.level_R.setValue(0)
            return
        cur = self.current_play_time()
        if cur >= self.audio_total_dur:
            if self.loop_check.isChecked():
                self.play_from(0)
                return
            else:
                self.stop_clicked()
                return
        self.wave_canvas.update_progress(cur)
        self.spec_canvas.update_cursor(cur)
        self.update_time_label(cur)
        self._update_master_level(cur)

    # ---------- slider seek ----------
    def on_slider_pressed(self):
        self.slider_is_dragging = True

    def on_slider_released(self):
        self.slider_is_dragging = False
        if self.audio_last is None or self.audio_total_dur <= 0:
            return
        value = self.seek_slider.value() / 1000.0
        new_time = value * self.audio_total_dur
        new_sample = int(new_time * SAMPLE_RATE)
        if self.play_state == "playing":
            self.play_from(new_sample)
        else:
            self.play_start_sample = new_sample
            self.wave_canvas.update_progress(new_time)
            self.spec_canvas.update_cursor(new_time)
            self.update_time_label(new_time)
            self._update_master_level(new_time)

    def on_slider_moved(self, value):
        if self.audio_last is None or self.audio_total_dur <= 0:
            return
        new_time = (value / 1000.0) * self.audio_total_dur
        self.wave_canvas.update_progress(new_time)
        self.spec_canvas.update_cursor(new_time)
        self.update_time_label(new_time)
        self._update_master_level(new_time)

    # ---------- AI / Clip library ----------
    def ai_generate_melody(self):
        """AI: random walk trên thang C major, duration ngẫu nhiên."""
        scale = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
        durations = [0.25, 0.5, 1.0, 1.5]
        probs = [0.3, 0.4, 0.2, 0.1]
        length = 32

        tokens = []
        last = np.random.choice(scale)
        for _ in range(length):
            idx = scale.index(last)
            step = np.random.choice([-2, -1, 0, 1, 2])
            new_idx = max(0, min(len(scale) - 1, idx + step))
            last = scale[new_idx]
            dur = float(np.random.choice(durations, p=probs))
            tokens.append(f"{last}:{dur}")

        self.script_edit.setPlainText(" ".join(tokens))

    def ai_generate_bassline(self):
        """AI: bassline thấp, nhịp đều."""
        scale = ["C3", "D3", "E3", "F3", "G3", "A3", "B2", "C3"]
        durations = [0.5, 1.0, 1.0, 2.0]
        probs = [0.2, 0.4, 0.2, 0.2]
        length = 16

        tokens = []
        last = "C3"
        for _ in range(length):
            idx = scale.index(last)
            step = np.random.choice([-1, 0, 1])
            new_idx = max(0, min(len(scale) - 1, idx + step))
            last = scale[new_idx]
            dur = float(np.random.choice(durations, p=probs))
            tokens.append(f"{last}:{dur}")

        cur = self.script_edit.toPlainText().strip()
        new_block = " ".join(tokens)
        if cur:
            self.script_edit.setPlainText(cur + "\n" + new_block)
        else:
            self.script_edit.setPlainText(new_block)

    def quantize_durations(self):
        """Làm tròn duration về bội số 0.25 beat (giống quantize)."""
        text = self.script_edit.toPlainText()
        tokens = text.replace("\n", " ").split()
        out = []
        for tok in tokens:
            if ":" in tok:
                note_part, beat_part = tok.split(":", 1)
                try:
                    beats = float(beat_part)
                    q = round(beats * 4) / 4.0
                    out.append(f"{note_part}:{q:g}")
                except ValueError:
                    out.append(tok)
            else:
                out.append(tok)
        self.script_edit.setPlainText(" ".join(out))

    def apply_loop_preset(self, item):
        """Double-click clip library -> chèn pattern mẫu."""
        name = item.text()
        if name == "Chill Piano Arp":
            clip = "C4:0.5 E4:0.5 G4:0.5 B4:0.5 D5:0.5 G4:0.5 E4:0.5 C4:0.5"
        elif name == "EDM Lead Line":
            clip = "E4:0.25 G4:0.25 A4:0.5 E4:0.25 G4:0.25 B4:0.5"
        elif name == "Trap HiHat":
            clip = "R:0.25 C5:0.25 R:0.25 C5:0.25 C5:0.25 C5:0.25"
        elif name == "Basic Drum Groove":
            clip = "C3:0.5 R:0.5 C3:0.5 R:0.5"
        elif name == "Simple Bassline":
            clip = "C3:1 G2:1 A2:1 F2:1"
        else:
            clip = ""

        if not clip:
            return

        cur = self.script_edit.toPlainText().strip()
        if cur:
            self.script_edit.setPlainText(cur + "\n" + clip)
        else:
            self.script_edit.setPlainText(clip)


# ================== MAIN ==================
def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
