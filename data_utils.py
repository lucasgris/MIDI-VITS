import time
import os
import random
import numpy as np
import torch
import torch.utils.data
import pretty_midi
# import librosa
import torchaudio
import torchaudio.functional as F

import commons 
from mel_processing import spectrogram_torch, spec_to_mel_torch
from utils import load_wav_to_torch, load_metadata

   
class MidiAudioLoader(torch.utils.data.Dataset):
    """
        1) loads audio and MIDI pairs
        2) normalizes MIDI and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """
    def __init__(self, audiopaths, hparams):
        self.audiopaths = load_metadata(audiopaths)
        self.max_wav_value = hparams.data.max_wav_value
        self.sampling_rate = hparams.data.sampling_rate
        self.filter_length  = hparams.data.filter_length
        self.hop_length     = hparams.data.hop_length
        self.win_length     = hparams.data.win_length
        self.spec_len = hparams.train.max_speclen
        self.cond_style = hparams.model.cond_style
        self.style_to_id = dict(hparams.data.style_ids)
        
        random.seed(1234)
        random.shuffle(self.audiopaths)
        self._filter()

    def _filter(self):
        """
        Filter text & store spec lengths
        """
        lengths = []
        new_audiopaths = []
        style_ids = []
        for audiopath, style in self.audiopaths:
            if not os.path.exists(audiopath):
                print("Audio not found: {}".format(audiopath))
                continue
            # Tenta primeiro .mid, depois .midi
            midi_path = audiopath.replace(".wav", ".mid")
            if not os.path.exists(midi_path):
                midi_path = audiopath.replace(".wav", ".midi")
                if not os.path.exists(midi_path):
                    print("MIDI not found: {} or {}".format(
                        audiopath.replace(".wav", ".mid"),
                        audiopath.replace(".wav", ".midi")))
                    continue
            new_audiopaths.append(audiopath)
            style_ids.append(self.style_to_id.get(style, 0))
            lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        self.lengths = lengths
        self.audiopaths = new_audiopaths
        self.styles_ids = style_ids

    def get_data(self, filename):
        audio, sampling_rate = load_wav_to_torch(filename)
        
        # Garantir que temos um tensor 1D (mono)
        if audio.dim() > 1:
            if audio.shape[0] == 2 or audio.shape[1] == 2:  # Estéreo
                # Se é estéreo [2, samples] ou [samples, 2]
                if audio.shape[0] == 2:
                    audio = torch.mean(audio, dim=0)  # Média dos canais
                else:
                    audio = torch.mean(audio, dim=1)  # Média dos canais
            else:
                audio = audio.flatten()  # Achatar tensor multidimensional
        
        if sampling_rate != self.sampling_rate:
            # Reamostragem usando torchaudio.functional para melhor performance
            audio = F.resample(audio, orig_freq=sampling_rate, new_freq=self.sampling_rate)
            sampling_rate = self.sampling_rate
        audio_norm = audio / self.max_wav_value
        audio_norm = audio_norm.unsqueeze(0)
        spec_filename = filename.replace(".wav", ".spec.pt")
        if os.path.exists(spec_filename):
            spec = torch.load(spec_filename)
        else:
            spec = spectrogram_torch(audio_norm, self.filter_length,
                self.sampling_rate, self.hop_length, self.win_length,
                center=False)
            spec = torch.squeeze(spec, 0)
            torch.save(spec, spec_filename)
        
        audio_duration = audio.size(0) / self.sampling_rate
        # Calcula ou carrega o piano roll
        # Aqui, em vez de utilizar o tensor MIDI pré-salvo, usamos o arquivo MIDI original (.mid)
        piano_roll_filename = filename.replace(".wav", ".piano_roll.pt")
        if os.path.exists(piano_roll_filename):
            piano_roll = torch.load(piano_roll_filename)
        else:
            # Tenta primeiro .mid, depois .midi
            midi_path = filename.replace(".wav", ".mid")
            if not os.path.exists(midi_path):
                midi_path = filename.replace(".wav", ".midi")
            # Carrega o arquivo MIDI com pretty_midi
            midi_data = pretty_midi.PrettyMIDI(midi_path)
            # Configura o fs do piano roll para que o número de frames seja igual ao do espectrograma.
            # Como o espectrograma foi calculado com hop_length, o fs ideal é:
            fs_midi = self.sampling_rate / self.hop_length
            
            piano_roll = midi_data.get_piano_roll(fs=fs_midi)
            
            n_frames = int(audio_duration * fs_midi)
            if audio_duration < piano_roll.shape[1] / fs_midi:
                piano_roll = piano_roll[:, :n_frames]
            else:
                piano_roll = np.pad(piano_roll, ((0, 0), (0, n_frames - piano_roll.shape[1])),
                                    mode='constant', constant_values=0)
            # Converte para tensor torch (opcionalmente, pode-se normalizar ou padronizar)
            piano_roll = torch.tensor(piano_roll, dtype=torch.float)
            torch.save(piano_roll, piano_roll_filename)
        return piano_roll, spec, audio_norm

    def __getitem__(self, index):
        return *self.get_data(self.audiopaths[index]), self.styles_ids[index]

    def __len__(self):
        return len(self.audiopaths)


class MidiAudioCollate():
    """ Zero-pads model inputs and targets
    """
    def __init__(self, hps):
        self.hps = hps

    def __call__(self, batch):
        """Collate's training batch from normalized MIDI and audio
        PARAMS
        ------
        batch: [midi_normalized, spec_normalized, wav_normalized]
        """
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].size(1) for x in batch]),
            dim=0, descending=True)
        
        max_spec_len = max([x[1].size(1) for x in batch])
        max_wav_len = max([x[2].size(1) for x in batch])

        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))
        
        style_ids = torch.LongTensor(len(batch))
        
        midi_padded = torch.FloatTensor(len(batch), batch[0][0].size(0), max_spec_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        midi_padded.zero_()
        spec_padded.zero_()
        wav_padded.zero_()
        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]
            
            midi = row[0]
            midi_padded[i, :, :midi.size(1)] = midi

            spec = row[1]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, :wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)
            
            style_ids[i] = row[3]
        
        spec_seglen = spec_lengths[-1] if spec_lengths[-1] < self.hps.train.max_speclen + 1 else self.hps.train.max_speclen + 1
        wav_seglen = spec_seglen * self.hps.data.hop_length 

        spec_padded, ids_slice = commons.rand_spec_segments(spec_padded, spec_lengths, spec_seglen)
        wav_padded = commons.slice_segments(wav_padded, ids_slice * self.hps.data.hop_length, wav_seglen)

        midi_padded = commons.slice_segments(midi_padded, ids_slice, spec_seglen)[:,:,:-1]
    
        spec_padded = spec_padded[:,:,:-1]
        wav_padded = wav_padded[:,:,:-self.hps.data.hop_length]

        return midi_padded, spec_padded, wav_padded, style_ids


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Maintain similar input lengths in a batch.
    Length groups are specified by boundaries.
    Ex) boundaries = [b1, b2, b3] -> any batch is included either {x | b1 < length(x) <=b2} or {x | b2 < length(x) <= b3}.
  
    It removes samples which are not included in the boundaries.
    Ex) boundaries = [b1, b2, b3] -> any x s.t. length(x) <= b1 or length(x) > b3 are discarded.
    """
    def __init__(self, dataset, batch_size, boundaries, num_replicas=None, rank=None, shuffle=True):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries
  
        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas
  
    def _create_buckets(self):
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)
  
        for i in range(len(buckets) - 1, 0, -1):
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i+1)
  
        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.batch_size
            rem = (total_batch_size - (len_bucket % total_batch_size)) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket
  
    def __iter__(self):
      # deterministically shuffle based on epoch
      g = torch.Generator()
      g.manual_seed(self.epoch)
  
      indices = []
      if self.shuffle:
          for bucket in self.buckets:
              indices.append(torch.randperm(len(bucket), generator=g).tolist())
      else:
          for bucket in self.buckets:
              indices.append(list(range(len(bucket))))
  
      batches = []
      for i in range(len(self.buckets)):
          bucket = self.buckets[i]
          len_bucket = len(bucket)
          ids_bucket = indices[i]
          num_samples_bucket = self.num_samples_per_bucket[i]
  
          # add extra samples to make it evenly divisible
          rem = num_samples_bucket - len_bucket
          ids_bucket = ids_bucket + ids_bucket * (rem // len_bucket) + ids_bucket[:(rem % len_bucket)]
  
          # subsample
          ids_bucket = ids_bucket[self.rank::self.num_replicas]
  
          # batching
          for j in range(len(ids_bucket) // self.batch_size):
              batch = [bucket[idx] for idx in ids_bucket[j*self.batch_size:(j+1)*self.batch_size]]
              batches.append(batch)
  
      if self.shuffle:
          batch_ids = torch.randperm(len(batches), generator=g).tolist()
          batches = [batches[i] for i in batch_ids]
      self.batches = batches
  
      assert len(self.batches) * self.batch_size == self.num_samples
      return iter(self.batches)
  
    def _bisect(self, x, lo=0, hi=None):
      if hi is None:
          hi = len(self.boundaries) - 1
  
      if hi > lo:
          mid = (hi + lo) // 2
          if self.boundaries[mid] < x and x <= self.boundaries[mid+1]:
              return mid
          elif x <= self.boundaries[mid]:
              return self._bisect(x, lo, mid)
          else:
              return self._bisect(x, mid + 1, hi)
      else:
          return -1

    def __len__(self):
        return self.num_samples // self.batch_size
