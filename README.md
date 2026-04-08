# Real-Time Phase Vocoder

A Python implementation of a phase vocoder for audio pitch shifting. Supports both offline file-based processing and real-time microphone input. Built as a DSP project to explore the theory behind pitch shifting and time-stretching.

## What is a Phase Vocoder?

A phase vocoder analyzes audio in the frequency domain using Short-Time Fourier Transforms (STFT). By tracking and manipulating the phase of each frequency bin across frames, you can independently control the pitch and duration of a signal. This project uses it for pitch shifting: stretching the signal in time via phase interpolation, then resampling it back to the original length to shift pitch without changing duration.

## Offline Mode

The core `PhaseVocoder` class processes a full audio buffer. It breaks the signal into overlapping windowed frames, runs FFT analysis on each, tracks instantaneous frequency via phase differences between frames, accumulates phase to time-stretch the signal, then overlap-adds the resynthesized frames back together. The stretched output is resampled to produce the final pitch shift. There is also a Tkinter GUI that lets you load a WAV file, set a pitch shift in semitones, process it, play back the original or shifted audio, and view spectrograms side by side.

## Real-Time Mode

The `RealTimePhaseVocoder` class applies the same algorithm to live microphone input using `sounddevice` streams. Audio is captured in blocks, fed into a sliding buffer, and processed frame by frame with output written back to the speaker in the same callback. Silence detection is included to skip processing on quiet frames and avoid artifacts. The GUI also supports real-time mode with an adjustable pitch slider. There is inherent latency in real-time overlap-add processing. This is a known trade-off, not a bug.

## Running the Demos

To run the offline demo, run `demo.py`. It loads a WAV file from the examples folder, shifts pitch up by 4 semitones, saves the output, and plots a spectrogram comparison.

To run the real-time CLI demo, run `realtime_demo.py --semitones -4`. Negative values lower the pitch, positive values raise it.

To open the GUI, run `phase_vocoder/GUI.py`.

To run the sine wave test, run `tests/test_vocoder_sine.py`. It generates a 440 Hz tone, applies a 4-semitone shift, and verifies the output frequency is close to the expected ~554 Hz.

## Dependencies

Install dependencies with `pip install -r requirements.txt`. Key packages are numpy, scipy, soundfile, sounddevice, librosa, numba, and matplotlib.

Real-time audio requires a working microphone and speakers. It will not work correctly in headless or virtual environments.

## Known Limitations

Phase vocoder pitch shifting can produce phasiness or metallic artifacts on harmonic content like vocals or instruments — this is a fundamental characteristic of the algorithm, not a flaw in the implementation. Large shifts beyond around 6 semitones tend to sound increasingly unnatural without formant preservation.
