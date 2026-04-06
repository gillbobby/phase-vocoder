import numpy as np
import soundfile as sf

def time_stretch(audio, factor, frame_len=2048, hop_len=512):
    """
    Time-stretch audio without changing pitch.
    
    Parameters:
    - audio: input audio signal
    - factor: stretch factor (>1 = slower, <1 = faster)
    - frame_len: FFT frame length
    - hop_len: hop length
    
    Returns:
    - stretched audio
    """
    from .core import PhaseVocoder
    
    # First pass: phase vocoder with pitch shift = 1.0
    pv = PhaseVocoder(frame_len, hop_len, pitch_shift=1.0)
    processed = pv.process(audio)

    new_length = int(len(processed) / factor)
    stretched = np.interp(
        np.linspace(0, len(processed), new_length),
        np.arange(len(processed)),
        processed
    )
    
    return stretched

def pitch_shift(audio, semitones, frame_len=2048, hop_len=512, sample_rate=44100):
    """
    Pitch shift audio while preserving duration.
    
    Parameters:
    - audio: input audio signal
    - semitones: number of semitones to shift (positive = up, negative = down)
    - frame_len: FFT frame length
    - hop_len: hop length
    - sample_rate: audio sample rate
    
    Returns:
    - pitch-shifted audio
    """
    from .core import PhaseVocoder
    
    shift_factor = 2 ** (semitones / 12)
    pv = PhaseVocoder(frame_len, hop_len, sample_rate, pitch_shift=shift_factor)
    return pv.process(audio)

def read_audio(file_path, sample_rate=None):
    """Read audio file and optionally resample."""
    audio, sr = sf.read(file_path)
    if sample_rate is not None and sr != sample_rate:
        from librosa import resample
        audio = resample(audio, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate
    return audio, sr

def write_audio(file_path, audio, sample_rate):
    """Write audio to file."""
    sf.write(file_path, audio, sample_rate)