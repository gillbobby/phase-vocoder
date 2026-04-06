import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import soundfile as sf
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import resample, spectrogram

from phase_vocoder.core import PhaseVocoder
from phase_vocoder.realtime import RealTimePhaseVocoder

# The main GUI app
class PitchShiftApp:
    def __init__(self, root):
        self.root = root
        root.title("Phase Vocoder Pitch Shifter")

        self.mode = tk.StringVar(value="offline")
        self.pitch_semitones = tk.DoubleVar(value=0.0)

        # Mode selection
        mode_frame = tk.Frame(root)
        mode_frame.pack(pady=5)
        tk.Radiobutton(mode_frame, text="Offline", variable=self.mode, value="offline", command=self.switch_mode).pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Real-Time", variable=self.mode, value="realtime", command=self.switch_mode).pack(side=tk.LEFT)

        # Pitch slider
        pitch_frame = tk.Frame(root)
        pitch_frame.pack(pady=5)
        
        tk.Label(pitch_frame, text="Pitch shift (semitones):").pack(anchor="center")
        # Slider below label, centered
        self.pitch_slider = tk.Scale(
            pitch_frame, from_=-12, to=12, resolution=1, orient=tk.HORIZONTAL,
            length=300,  # wider for finer control
            variable=self.pitch_semitones, command=self.update_pitch
        )
        self.pitch_slider.pack(anchor="center")

        # Numeric value display
        self.pitch_value_label = tk.Label(pitch_frame, text="0 semitones")
        self.pitch_value_label.pack(anchor="center")
        # Offline controls frame
        self.offline_frame = tk.Frame(root)
        self.offline_frame.pack(pady=10)

        tk.Button(self.offline_frame, text="Load Audio", command=self.load_audio).pack()
        tk.Button(self.offline_frame, text="Process Pitch Shift", command=self.process_audio).pack(pady=5)
        
                
        self.play_source = tk.StringVar(value="Original")

        playback_frame = tk.Frame(self.offline_frame)
        playback_frame.pack(pady=5)

        tk.Label(playback_frame, text="Playback:").pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(playback_frame, text="Original",
                    variable=self.play_source, value="original").pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(playback_frame, text="Shifted",
                    variable=self.play_source, value="shifted").pack(side=tk.LEFT, padx=5)

        play_frame = tk.Frame(self.offline_frame)
        play_frame.pack(pady=5)
        tk.Button(play_frame, text="Play", command=self.play_offline).pack(side=tk.LEFT)
        tk.Button(play_frame, text="Pause", command=self.pause_offline).pack(side=tk.LEFT)
        tk.Button(play_frame, text="Resume", command=self.resume_offline).pack(side=tk.LEFT)

        tk.Button(self.offline_frame, text="Plot Spectrogram", command=self.plot_offline).pack(pady=5)

        # Real-time controls frame
        self.realtime_frame = tk.Frame(root)

        tk.Button(self.realtime_frame, text="Start Real-Time Pitch Shift", command=self.start_realtime).pack(pady=5)
        tk.Button(self.realtime_frame, text="Stop Real-Time Pitch Shift", command=self.stop_realtime).pack(pady=5)

        # Init variables
        self.audio = None
        self.sr = None
        self.processed = None

        self.playback_stream = None
        self.playback_index = 0
        self.paused = False

        self.realtime_vocoder = None

        self.switch_mode()

    def switch_mode(self):
        if self.mode.get() == "offline":
            self.realtime_frame.pack_forget()
            self.offline_frame.pack()
        else:
            self.offline_frame.pack_forget()
            self.realtime_frame.pack()
            
    def update_pitch(self, value=None):
        semitones = self.pitch_semitones.get()
        self.pitch_value_label.config(text=f"{semitones:.1f} semitones")
        factor = 2 ** (semitones / 12)
        if self.realtime_vocoder and self.realtime_vocoder.running:
            self.realtime_vocoder.update_pitch(factor)

    # ---- Offline Mode Methods ----

    def load_audio(self):
        file = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if not file:
            return
        self.audio, self.sr = sf.read(file)
        if self.audio.ndim > 1:
            self.audio = self.audio[:, 0]
        messagebox.showinfo("Loaded", f"Loaded {file} at {self.sr} Hz")

    def process_audio(self):
        if self.audio is None:
            messagebox.showerror("Error", "No audio loaded.")
            return
        semitones = self.pitch_semitones.get()
        factor = 2 ** (semitones / 12)

        pv = PhaseVocoder(frame_len=1024, hop_len=256, sample_rate=self.sr, pitch_shift=factor)
        stretched = pv.process(self.audio)
        shifted = resample(stretched, num=int(len(stretched) / factor))
        shifted = shifted / np.max(np.abs(shifted)) * 0.8
        self.processed = shifted
        messagebox.showinfo("Done", f"Processed audio with {semitones:.2f} semitones shift.")

    def _playback_callback(self, outdata, frames, time, status):
        if status:
            print(status)
        if self.paused:
            outdata.fill(0)
            return

        # Choose data based on radio button dynamically
        if self.play_source.get() == "original":
            data = self.audio
        else:
            data = self.processed

        end = self.playback_index + frames
        chunk = data[self.playback_index:end]

        if len(chunk) < frames:
            outdata[:len(chunk), 0] = chunk
            outdata[len(chunk):, 0] = 0
            raise sd.CallbackStop()
        else:
            outdata[:, 0] = chunk
            self.playback_index = end


    def play_offline(self):
        if self.play_source.get() == "shifted" and self.processed is None:
            messagebox.showerror("Error", "No processed audio to play.")
            return

        if self.playback_stream:
            self.playback_stream.stop()
            self.playback_stream.close()
            self.playback_stream = None

        self.playback_index = 0
        self.paused = False
        self.playback_stream = sd.OutputStream(
            samplerate=self.sr,
            channels=1,
            callback=self._playback_callback)
        self.playback_stream.start()


    def pause_offline(self):
        self.paused = True

    def resume_offline(self):
        self.paused = False

    def plot_offline(self):
        if self.processed is None:
            messagebox.showerror("Error", "No processed audio to plot.")
            return
        
        plt.figure(figsize=(12, 8))
        if np.allclose(self.audio[:self.sr], 0):
            messagebox.showerror("Error", "Original audio is silent or too short.")
            return
        # Time-domain comparison
        plt.subplot(2, 1, 1)
        plt.specgram(self.audio[:self.sr], Fs=self.sr, NFFT=512, noverlap=256)
        plt.title("Original Audio Spectrogram")
        plt.ylim(0, 10000)
        plt.xlabel("Time [s]")
        plt.ylabel("Frequency [Hz]")
        
        plt.subplot(2, 1, 2)
        plt.specgram(self.processed[:self.sr], Fs=self.sr, NFFT=512, noverlap=256)
        plt.title("Pitch-Shifted Spectrogram")
        plt.ylim(0, 10000)
        plt.xlabel("Time [s]")
        plt.ylabel("Frequency [Hz]")

        plt.tight_layout()
        plt.show()

    # ---- Real-time Mode Methods ----
    def start_realtime(self):
        if self.realtime_vocoder and self.realtime_vocoder.running:
            messagebox.showinfo("Info", "Real-time vocoder already running.")
            return

        semitones = self.pitch_semitones.get()
        factor = 2 ** (semitones / 12)

        self.realtime_vocoder = RealTimePhaseVocoder(frame_len=1024, hop_len=256, sample_rate=self.sr, pitch_shift=factor)
        
        # Run the stream in a separate thread so it doesn't block GUI
        def run_rt():
            self.realtime_vocoder.start()

        self.rt_thread = threading.Thread(target=run_rt, daemon=True)
        self.rt_thread.start()
        messagebox.showinfo("Info", "Real-time pitch vocoder started.")

    def stop_realtime(self):
        if self.realtime_vocoder:
            self.realtime_vocoder.stop()
            self.realtime_vocoder = None
            messagebox.showinfo("Info", "Real-time pitch vocoder stopped.")
        else:
            messagebox.showinfo("Info", "Real-time vocoder is not running.")

if __name__ == "__main__":
    root = tk.Tk()
    app = PitchShiftApp(root)
    root.mainloop()

