import numpy as np
from scipy.signal import get_window
from scipy.fft import rfft, irfft
from numba import jit

class PhaseVocoder:
    def __init__(self, frame_len=2048, hop_len=512, sample_rate=44100, pitch_shift=1.0):
        self.frame_len = frame_len
        self.hop_len = hop_len
        self.sample_rate = sample_rate
        self.pitch_shift = pitch_shift
        
        # using sqrt Hann window 
        self.window = np.sqrt(get_window('hann', frame_len))
        self.synthesis_window = self.window.copy()
    
        self.omega = (2 * np.pi * hop_len / frame_len) * np.arange(0, frame_len//2 + 1)
        self.reset()

    def reset(self):
        self.prev_phase = np.zeros(self.frame_len // 2 + 1)
        self.phase_cum = np.zeros(self.frame_len // 2 + 1)

    def process(self, audio):
        """Robust phase vocoder implementation with guaranteed output"""
        output_len = int(len(audio) * self.pitch_shift) + self.frame_len * 2
        output = np.zeros(output_len)
        
        syn_hop = int(self.hop_len * self.pitch_shift)
        output_pos = 0
        
        for i in range(0, len(audio) - self.frame_len + 1, self.hop_len):
         
            frame = audio[i:i+self.frame_len] * self.window
            spectrum = rfft(frame)
            mag = np.abs(spectrum)
            phase = np.angle(spectrum)
            
            # phase processing 
            delta_phi = phase - self.prev_phase
            self.prev_phase = phase.copy()
            
            delta_phi -= self.omega
            
            delta_phi = np.mod(delta_phi + np.pi, 2 * np.pi) - np.pi
            
            inst_freq = self.omega + delta_phi / self.hop_len
            
            self.phase_cum += inst_freq * syn_hop
            
            new_spectrum = mag * np.exp(1j * self.phase_cum)
            new_frame = irfft(new_spectrum) * self.synthesis_window

            end_pos = output_pos + self.frame_len
            if end_pos <= len(output):
                output[output_pos:end_pos] += new_frame
            
            output_pos += syn_hop
        
        # take out valid output and normalize
        valid_output = output[:output_pos]
        valid_output = valid_output / np.max(np.abs(valid_output)) * 0.9
        
        return valid_output