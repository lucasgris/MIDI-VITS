import numpy as np
import torch
from torch.utils.data import DataLoader
from data_utils import MidiAudioLoader, MidiAudioCollate
import yaml
import os
import matplotlib.pyplot as plt

# Load hyperparameters (assuming you have a YAML config file)
class HParams:
    def __init__(self, dict_params):
        for key, value in dict_params.items():
            if isinstance(value, dict):
                setattr(self, key, HParams(value))
            else:
                setattr(self, key, value)

config_path = "configs/base.json"

with open(config_path, "r") as f:
    data = f.read()
      
hparams = HParams(yaml.safe_load(data))

# Dataset initialization
dataset = MidiAudioLoader("filelists/train.txt", hparams)  # Adjust path to filelist

# Define collate function
collate_fn = MidiAudioCollate(hparams)

# Create DataLoader
batch_size = 64  # Adjust as needed
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=8, persistent_workers = True)

# Load a batch
for batch in dataloader:
    midi_padded, spec_padded, wav_padded = batch
    print(f"\tMIDI shape: {midi_padded.shape}")
    print(f"\tSpectrogram shape: {spec_padded.shape}")
    print(f"\tWaveform shape: {wav_padded.shape}")
    
    # Convert tensors to numpy for visualization
    midi_padded = midi_padded[0].squeeze(0).cpu().numpy()  # MIDI roll
    spec_padded = spec_padded[0].squeeze(0).cpu().numpy()  # Spectrogram
    wav_padded = wav_padded[0].squeeze(0).cpu().numpy()    # Waveform
    
    # fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    # # Plot MIDI
    # axs[0].imshow(midi_padded, aspect='auto', origin='lower', cmap='gray_r')
    # axs[0].set_title("MIDI Piano Roll")
    # axs[0].set_xlabel("Time")
    # axs[0].set_ylabel("MIDI Note")

    # # Plot Spectrogram
    # # axs[1].imshow(spec_padded, aspect='auto', origin='lower', cmap='magma')
    # axs[1].imshow(np.log1p(spec_padded), aspect='auto', origin='lower', cmap='magma')
    # axs[1].set_title("Mel Spectrogram")
    # axs[1].set_xlabel("Time")
    # axs[1].set_ylabel("Frequency")

    # plt.tight_layout()
    # plt.show()