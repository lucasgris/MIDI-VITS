# MIDI-VITS: MIDI-to-Audio Synthesis using VITS

MIDI-VITS is an adaptation of the [VITS](https://arxiv.org/abs/2106.06103) framework for audio synthesis from MIDI data. This project modifies the original Text-to-Speech (TTS) architecture to work with MIDI representations, enabling high-quality audio generation from MIDI files.

## Overview

This project utilizes the end-to-end VITS framework for high-quality waveform reconstruction, adapted to process MIDI data instead of text. The model is trained on pairs of MIDI and corresponding audio files, learning to map piano roll representations to mel spectrograms and subsequently to audio.

### Key Features

- **MIDI-to-Audio Synthesis**: Converts MIDI files directly to high-quality audio
- **Piano Roll Processing**: Uses piano roll representations extracted from MIDI files
- **End-to-End Framework**: Based on VITS architecture for efficient synthesis
- **Style Support**: Allows conditioning by style/performer during synthesis

## Prerequisites

1. Clone this repository: `git clone <repository-url>`

2. Navigate to the directory: `cd MIDI-VITS`

3. Install Python dependencies: `pip install -r requirements.txt`

4. Prepare your dataset with pairs of MIDI (.mid) and audio (.wav) files

## Dataset Structure

The model expects paired files organized as follows:

```
dataset/
├── audio1.wav
├── audio1.mid
├── audio2.wav
├── audio2.mid
└── ...
```

For each audio file `.wav`, there must be a corresponding MIDI file `.mid` with the same base name.

## Inference Example

To generate audio from a MIDI file:

```python
# MIDI-to-audio synthesis
CUDA_VISIBLE_DEVICES=0 python convert.py --hpfile configs/config.json --ptfile checkpoints/model.pth --txtpath convert.txt --outdir outputs/
```

The `convert.txt` file should contain paths to the MIDI files you want to synthesize.

## Training Example

1. **Data Preparation**

```python
# Create file lists for training and validation
python preprocess_flist.py

# The model automatically processes MIDI files to piano rolls during training
```

2. **Training**

```python
# Train the MIDI-VITS model
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/config.json -m midi_vits
```

## Configuration

Model configurations are in `configs/config.json`. Important parameters include:

- `sampling_rate`: Audio sampling rate (default: 22050)
- `hop_length`: Hop size for spectrogram extraction
- `midi_dim`: MIDI representation dimension (128 for standard piano roll)
- `style_ids`: Mapping of styles/performers to numeric IDs

## Main Files

- `train.py`: Main training script
- `convert.py`: Inference/conversion script
- `data_utils.py`: MIDI/audio data loading and processing
- `models.py`: Model architecture adapted for MIDI
- `configs/`: Configuration files

## References

Based on the following projects:
- [VITS](https://github.com/jaywalnut310/vits) - Base architecture
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - Vocoder
- [FreeVC](https://github.com/OlaWod/FreeVC) - Adapted base code
