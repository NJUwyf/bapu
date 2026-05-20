import os
import math
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
import librosa
import pretty_midi

from model import (
    SAMPLE_RATE, HOP_LENGTH, HARMONICS, N_HARMONICS,
    N_FREQ_BINS_CONTOUR, N_FREQ_BINS_NOTE, BINS_PER_SEMITONE,
    FMIN, N_SEMITONES,
)

# midi note range that we predict on the note head
MIDI_MIN = 24
MIDI_MAX = MIDI_MIN + N_SEMITONES - 1


# ---------------------- HCQT ----------------------
def _max_bins_under_nyquist(fmin: float, sr: int, bins_per_octave: int, requested_bins: int) -> int:
    """
    Largest number of CQT bins so that the highest center frequency stays below Nyquist.
    Center freq of bin k: fmin * 2^(k / bins_per_octave). We need fmin*2^((B-1)/bpo) < sr/2.
    """
    nyq = sr / 2.0
    if fmin >= nyq:
        return 0
    max_b = int(math.floor(bins_per_octave * math.log2(nyq / fmin))) + 1
    # leave one bin of safety margin (librosa also rejects equality)
    max_b = max(0, max_b - 1)
    return min(requested_bins, max_b)


def compute_hcqt(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Harmonic CQT: stack multiple CQTs computed with fmin scaled by each harmonic.
    Returns array of shape (N_HARMONICS, T, F).

    For harmonics whose fmin would push freqs above Nyquist, we reduce n_bins
    and zero-pad on the top end so all harmonics keep the same F.
    """
    bins_per_octave = 12 * BINS_PER_SEMITONE
    cqts = []
    # we also need T to match; pick T from harmonic=1 (always valid)
    ref_T = None

    for h in HARMONICS:
        fmin_h = FMIN * h
        n_bins_h = _max_bins_under_nyquist(
            fmin_h, sr, bins_per_octave, N_FREQ_BINS_CONTOUR
        )

        if n_bins_h <= 0:
            # whole band above Nyquist -> all zeros
            if ref_T is None:
                # compute a dummy CQT with h=1 to learn T
                C_ref = librosa.cqt(
                    y=y, sr=sr,
                    hop_length=HOP_LENGTH,
                    fmin=FMIN,
                    n_bins=N_FREQ_BINS_CONTOUR,
                    bins_per_octave=bins_per_octave,
                )
                ref_T = C_ref.shape[1]
            C_full = np.zeros((N_FREQ_BINS_CONTOUR, ref_T), dtype=np.float32)
            cqts.append(C_full)
            continue

        C = librosa.cqt(
            y=y, sr=sr,
            hop_length=HOP_LENGTH,
            fmin=fmin_h,
            n_bins=n_bins_h,
            bins_per_octave=bins_per_octave,
        )
        C = np.abs(C).astype(np.float32)
        if ref_T is None:
            ref_T = C.shape[1]
        else:
            # make sure T is identical across harmonics
            if C.shape[1] != ref_T:
                if C.shape[1] > ref_T:
                    C = C[:, :ref_T]
                else:
                    C = np.pad(C, ((0, 0), (0, ref_T - C.shape[1])))

        # zero-pad on top (high-frequency end) so each harmonic has F = N_FREQ_BINS_CONTOUR
        if C.shape[0] < N_FREQ_BINS_CONTOUR:
            pad = N_FREQ_BINS_CONTOUR - C.shape[0]
            C = np.pad(C, ((0, pad), (0, 0)))
        cqts.append(C)

    H = np.stack(cqts, axis=0)                 # (H, F, T)
    # log-amplitude compression
    H = librosa.amplitude_to_db(H, ref=np.max) # dB
    H = (H + 80.0) / 80.0                       # normalize roughly to [0,1]
    H = np.clip(H, 0.0, 1.0)
    H = np.transpose(H, (0, 2, 1))             # (H, T, F)
    return H.astype(np.float32)


# ---------------------- MIDI -> targets ----------------------
def midi_to_targets(midi_path: str, n_frames: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        onset:   (T, N_FREQ_BINS_NOTE)
        note:    (T, N_FREQ_BINS_NOTE)
        contour: (T, N_FREQ_BINS_CONTOUR)
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    frame_sec = HOP_LENGTH / SAMPLE_RATE

    onset_t   = np.zeros((n_frames, N_FREQ_BINS_NOTE), dtype=np.float32)
    note_t    = np.zeros((n_frames, N_FREQ_BINS_NOTE), dtype=np.float32)
    contour_t = np.zeros((n_frames, N_FREQ_BINS_CONTOUR), dtype=np.float32)

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if n.pitch < MIDI_MIN or n.pitch > MIDI_MAX:
                continue
            note_idx = n.pitch - MIDI_MIN
            contour_idx = note_idx * BINS_PER_SEMITONE + (BINS_PER_SEMITONE // 2)

            start_f = int(round(n.start / frame_sec))
            end_f   = int(round(n.end   / frame_sec))
            start_f = max(0, min(n_frames - 1, start_f))
            end_f   = max(start_f + 1, min(n_frames, end_f))

            note_t[start_f:end_f, note_idx] = 1.0
            contour_t[start_f:end_f, contour_idx] = 1.0
            for d, w in zip([-1, 1], [0.5, 0.5]):
                j = contour_idx + d
                if 0 <= j < N_FREQ_BINS_CONTOUR:
                    contour_t[start_f:end_f, j] = np.maximum(
                        contour_t[start_f:end_f, j], w
                    )

            onset_t[start_f, note_idx] = 1.0
            if start_f + 1 < n_frames:
                onset_t[start_f + 1, note_idx] = max(onset_t[start_f + 1, note_idx], 0.5)
            if start_f - 1 >= 0:
                onset_t[start_f - 1, note_idx] = max(onset_t[start_f - 1, note_idx], 0.5)

    return onset_t, note_t, contour_t


# ---------------------- Dataset ----------------------
class BasicPitchDataset(Dataset):
    def __init__(
        self,
        music_dir: str = "music",
        midi_dir: str = "midi",
        segment_seconds: float = 2.0,
        augment: bool = True,
        cache_dir: str = "cache",
    ):
        self.music_dir = Path(music_dir)
        self.midi_dir = Path(midi_dir)
        self.segment_seconds = segment_seconds
        self.augment = augment
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)

        self.pairs: List[Tuple[Path, Path]] = []
        midi_map = {}
        for ext in ("*.mid", "*.midi", "*.MID", "*.MIDI"):
            for p in self.midi_dir.glob(ext):
                midi_map[p.stem.lower()] = p
        for ext in ("*.mp3", "*.wav", "*.MP3", "*.WAV", "*.flac"):
            for a in self.music_dir.glob(ext):
                key = a.stem.lower()
                if key in midi_map:
                    self.pairs.append((a, midi_map[key]))
        if not self.pairs:
            raise RuntimeError(
                f"No (audio, midi) pairs found in {music_dir} / {midi_dir}"
            )
        print(f"[Dataset] Found {len(self.pairs)} audio/MIDI pairs.")

        self.segment_frames = int(round(segment_seconds * SAMPLE_RATE / HOP_LENGTH))

    def __len__(self):
        return len(self.pairs)

    def _get_full(self, idx: int):
        audio_path, midi_path = self.pairs[idx]
        cache_file = self.cache_dir / f"{audio_path.stem}.npz"
        if cache_file.exists():
            d = np.load(cache_file)
            return d["hcqt"], d["onset"], d["note"], d["contour"]

        y, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        hcqt = compute_hcqt(y, SAMPLE_RATE)        # (H,T,F)
        n_frames = hcqt.shape[1]
        onset, note, contour = midi_to_targets(str(midi_path), n_frames)

        np.savez_compressed(
            cache_file,
            hcqt=hcqt.astype(np.float16),
            onset=onset.astype(np.float16),
            note=note.astype(np.float16),
            contour=contour.astype(np.float16),
        )
        return hcqt, onset, note, contour

    def __getitem__(self, idx: int):
        hcqt, onset, note, contour = self._get_full(idx)
        hcqt    = np.asarray(hcqt,    dtype=np.float32)
        onset   = np.asarray(onset,   dtype=np.float32)
        note    = np.asarray(note,    dtype=np.float32)
        contour = np.asarray(contour, dtype=np.float32)

        T = hcqt.shape[1]
        seg = self.segment_frames

        if T <= seg:
            pad = seg - T
            hcqt    = np.pad(hcqt,    ((0, 0), (0, pad), (0, 0)))
            onset   = np.pad(onset,   ((0, pad), (0, 0)))
            note    = np.pad(note,    ((0, pad), (0, 0)))
            contour = np.pad(contour, ((0, pad), (0, 0)))
            start = 0
        else:
            start = np.random.randint(0, T - seg)

        hcqt_seg    = hcqt   [:, start:start + seg, :]
        onset_seg   = onset  [   start:start + seg, :]
        note_seg    = note   [   start:start + seg, :]
        contour_seg = contour[   start:start + seg, :]

        # ---------- light data augmentation ----------
        if self.augment:
            g = np.random.uniform(0.8, 1.2)
            hcqt_seg = np.clip(hcqt_seg * g, 0.0, 1.0)

            if np.random.rand() < 0.5:
                hcqt_seg = np.clip(
                    hcqt_seg + np.random.normal(0, 0.01, hcqt_seg.shape).astype(np.float32),
                    0.0, 1.0,
                )

            if np.random.rand() < 0.3:
                t0 = np.random.randint(0, seg)
                tw = np.random.randint(1, max(2, seg // 20))
                hcqt_seg[:, t0:t0 + tw, :] = 0.0

            if np.random.rand() < 0.3:
                f0 = np.random.randint(0, N_FREQ_BINS_CONTOUR)
                fw = np.random.randint(1, 10)
                hcqt_seg[:, :, f0:f0 + fw] = 0.0

        return {
            "hcqt":    torch.from_numpy(hcqt_seg.copy()),
            "onset":   torch.from_numpy(onset_seg.copy()),
            "note":    torch.from_numpy(note_seg.copy()),
            "contour": torch.from_numpy(contour_seg.copy()),
        }