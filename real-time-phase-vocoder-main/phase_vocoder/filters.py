import numpy as np
from scipy.signal import firwin, lfilter

class FIRFilterBank:
    """
    FIR filter bank for audio post-processing.
    """
    
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.filters = {}
        
    def add_filter(self, name, cutoff, width=100, numtaps=101):
        """
        Add a FIR filter to the bank.
        
        Parameters:
        - name: identifier for the filter
        - cutoff: cutoff frequency (Hz)
        - width: transition width (Hz)
        - numtaps: number of filter taps
        """
        nyq = 0.5 * self.sample_rate
        cutoff_norm = cutoff / nyq
        width_norm = width / nyq
        
        if cutoff <= 0 or cutoff >= nyq:
            raise ValueError("Cutoff frequency must be between 0 and Nyquist frequency")
            
        self.filters[name] = firwin(numtaps, cutoff_norm, width=width_norm)
        
    def apply_filter(self, audio, name):
        """Apply a named filter to the audio."""
        if name not in self.filters:
            raise ValueError(f"Filter {name} not found")
        return lfilter(self.filters[name], 1.0, audio)
        
    def lowpass(self, audio, cutoff, width=100, numtaps=101):
        """Apply a lowpass filter to the audio."""
        self.add_filter('_temp_lowpass', cutoff, width, numtaps)
        filtered = self.apply_filter(audio, '_temp_lowpass')
        del self.filters['_temp_lowpass']
        return filtered
    
    def highpass(self, audio, cutoff, width=100, numtaps=101):
        """Apply a highpass filter to the audio."""
        nyq = 0.5 * self.sample_rate
        self.add_filter('_temp_highpass', cutoff, width, numtaps)
        filtered = self.apply_filter(audio, '_temp_highpass')
 
 
        filtered = audio - filtered
        del self.filters['_temp_highpass']
        return filtered