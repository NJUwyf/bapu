"""
Inference script for the trained Basic Pitch model.
- Loads an audio file (mp3/wav/flac)
- Computes HCQT
- Runs the model
- Post-processes onset/note posteriorgrams into note events
- Saves a MIDI file (and optionally a .npz with raw posteriorgrams)

Usage:
    edit the CFG dict below, then:
        python infer.py
"""
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import librosa
import pretty_midi

from model import (
    BasicPitch,
    SAMPLE_RATE, HOP_LENGTH,
    N_FREQ_BINS_NOTE, BINS_PER_SEMITONE, N_SEMITONES,
)
from dataset import compute_hcqt, MIDI_MIN


# ======================== CONFIG ========================
CFG = {
    "ckpt":            "final_v0.pt",
    "input_audio":     "",         # the audio file to transcribe
    "output_midi":     "out.mid",
    "save_posteriors": False,                    # also dump raw outputs to .npz
    "posteriors_npz":  "test_pred.npz",

    # ----- post-processing thresholds (tune these!) -----
    "onset_threshold":   0.6,    # min onset prob to start a note
    "frame_threshold":   0.3,    # min frame prob to sustain a note
    "min_note_frames":   6,      # discard notes shorter than this many frames (~35 ms)
    "infer_onset_from_frame": True,   # also start notes when frame activation rises sharply

    # ----- velocity mapping (based on note probability) -----
    "use_note_prob_for_velocity": True,   # if False, fallback to onset_peak or fixed velocity
    "note_velocity_threshold": 0.3,       # same as frame_threshold typically
    "max_velocity": 127,                  # maximum MIDI velocity (1-127)
    "fixed_velocity": 80,                 # used if use_note_prob_for_velocity is False

    # ----- chunking (to avoid GPU OOM on long audio) -----
    "chunk_seconds":   20.0,
    "overlap_seconds": 1.0,
}
# ========================================================


# --------------------------------------------------------------------
# 1. run the model on possibly-long audio (chunked, with overlap)
# --------------------------------------------------------------------
def run_model_chunked(
    model: torch.nn.Module,
    hcqt: np.ndarray,
    device: torch.device,
    chunk_frames: int,
    overlap_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    hcqt: (H, T, F) numpy float32
    Returns: onset, note, contour as numpy arrays of shape (T, F_*)
    """
    H, T, F = hcqt.shape
    onset_full   = np.zeros((T, N_FREQ_BINS_NOTE),    dtype=np.float32)
    note_full    = np.zeros((T, N_FREQ_BINS_NOTE),    dtype=np.float32)
    contour_full = np.zeros((T, F),                   dtype=np.float32)
    weight       = np.zeros((T,), dtype=np.float32)

    step = max(1, chunk_frames - overlap_frames)

    model.eval()
    with torch.no_grad():
        starts = list(range(0, max(1, T - overlap_frames), step))
        if starts[-1] + chunk_frames < T:
            starts.append(max(0, T - chunk_frames))

        for s in starts:
            e = min(T, s + chunk_frames)
            x = hcqt[:, s:e, :]                          # (H, t, F)
            # pad to chunk_frames if short
            if x.shape[1] < chunk_frames:
                pad = chunk_frames - x.shape[1]
                x = np.pad(x, ((0, 0), (0, pad), (0, 0)))
                pad_len = pad
            else:
                pad_len = 0

            xt = torch.from_numpy(x).unsqueeze(0).to(device)   # (1, H, t, F)
            out = model(xt)
            o = out["onset"  ].squeeze(0).cpu().numpy()
            n = out["note"   ].squeeze(0).cpu().numpy()
            c = out["contour"].squeeze(0).cpu().numpy()

            real_len = chunk_frames - pad_len
            o = o[:real_len]
            n = n[:real_len]
            c = c[:real_len]

            # triangular window for overlap-add
            L = real_len
            if overlap_frames > 0 and L > 2 * overlap_frames:
                w = np.ones(L, dtype=np.float32)
                ramp = np.linspace(0.0, 1.0, overlap_frames, endpoint=False)
                w[:overlap_frames] = ramp
                w[-overlap_frames:] = ramp[::-1]
            else:
                w = np.ones(L, dtype=np.float32)

            onset_full  [s:s + L] += o * w[:, None]
            note_full   [s:s + L] += n * w[:, None]
            contour_full[s:s + L] += c * w[:, None]
            weight      [s:s + L] += w

    weight = np.maximum(weight, 1e-6)
    onset_full   /= weight[:, None]
    note_full    /= weight[:, None]
    contour_full /= weight[:, None]
    return onset_full, note_full, contour_full


# --------------------------------------------------------------------
# 2. post-process posteriorgrams to (pitch, start, end) note events
#    Returns: (pitch_idx, start_frame, end_frame, avg_note_prob)
# --------------------------------------------------------------------
def posteriorgram_to_notes(
    onset: np.ndarray,           # (T, P)
    note: np.ndarray,            # (T, P)
    onset_thr: float,
    frame_thr: float,
    min_frames: int,
    infer_onset_from_frame: bool = True,
) -> List[Tuple[int, int, int, float]]:
    """
    Returns list of (pitch_idx, start_frame, end_frame, avg_note_prob).
    avg_note_prob is the mean note probability over the note's duration.
    """
    T, P = onset.shape

    # detect onset peaks: local max in time AND above threshold
    onset_peaks = np.zeros_like(onset, dtype=bool)
    onset_peaks[1:-1] = (
        (onset[1:-1] >= onset[:-2]) &
        (onset[1:-1] >= onset[2:]) &
        (onset[1:-1] >= onset_thr)
    )

    if infer_onset_from_frame:
        # also: where frame activation rises from below frame_thr to above frame_thr
        rising = np.zeros_like(note, dtype=bool)
        above = note >= frame_thr
        rising[1:] = above[1:] & (~above[:-1])
        onset_peaks = onset_peaks | rising

    events: List[Tuple[int, int, int, float]] = []
    frame_active = note >= frame_thr

    for p in range(P):
        peak_times = np.where(onset_peaks[:, p])[0]
        for t0 in peak_times:
            # walk forward while the frame head says the note is on
            t = t0
            # if the very first frame happens to be below frame_thr but onset is strong,
            # still allow it (give it at least 1 frame)
            while t < T and (frame_active[t, p] or t == t0):
                t += 1
            t_end = t
            if t_end - t0 < min_frames:
                continue
            # avoid overlapping duplicates: if previous event of same pitch ended after t0, skip
            if events and events[-1][0] == p and events[-1][2] > t0:
                continue

            # compute average note probability over the duration
            note_probs = note[t0:t_end, p]
            avg_note_prob = float(np.mean(note_probs))

            events.append((p, int(t0), int(t_end), avg_note_prob))

    return events


def events_to_midi(
    events: List[Tuple[int, int, int, float]],
    out_path: str,
    note_velocity_threshold: float = 0.3,
    max_velocity: int = 100,
    fixed_velocity: int = 80,
    use_note_prob_for_velocity: bool = True,
):
    """
    events: list of (pitch_idx, start_frame, end_frame, note_prob)
    note_prob used to compute velocity if use_note_prob_for_velocity=True.
    """
    frame_sec = HOP_LENGTH / SAMPLE_RATE
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano

    for pitch_idx, t0, t1, note_prob in events:
        midi_pitch = pitch_idx + MIDI_MIN
        if not (0 <= midi_pitch <= 127):
            continue
        start = t0 * frame_sec
        end   = t1 * frame_sec
        if end <= start:
            end = start + frame_sec

        if use_note_prob_for_velocity:
            # Map note_prob to velocity using threshold-linear mapping
            if note_prob <= note_velocity_threshold:
                continue   # skip note (should not happen as we already filtered by frame_thr)
            # velocity = (prob - thresh) / (1 - thresh) * max_velocity
            v = (note_prob - note_velocity_threshold) / (1.0 - note_velocity_threshold) * max_velocity
            v = int(round(max(1, min(max_velocity, v))))
        else:
            # fallback: use fixed velocity (or you could use onset peak if available, but we don't have it)
            v = fixed_velocity

        inst.notes.append(pretty_midi.Note(
            velocity=v, pitch=midi_pitch, start=start, end=end,
        ))

    pm.instruments.append(inst)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pm.write(out_path)


# --------------------------------------------------------------------
# 3. main
# --------------------------------------------------------------------
def main(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[infer] device = {device}")

    # ---- load model ----
    model = BasicPitch().to(device)
    ckpt = torch.load(cfg["ckpt"], map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    print(f"[infer] loaded checkpoint: {cfg['ckpt']}")

    # ---- load audio ----
    audio_path = cfg["input_audio"]
    print(f"[infer] loading audio: {audio_path}")
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    print(f"[infer] audio length = {len(y)/SAMPLE_RATE:.2f} s")

    # ---- HCQT ----
    print("[infer] computing HCQT ...")
    hcqt = compute_hcqt(y, SAMPLE_RATE)           # (H, T, F)
    print(f"[infer] hcqt shape = {hcqt.shape}")

    # ---- run model (chunked) ----
    chunk_frames   = int(round(cfg["chunk_seconds"]   * SAMPLE_RATE / HOP_LENGTH))
    overlap_frames = int(round(cfg["overlap_seconds"] * SAMPLE_RATE / HOP_LENGTH))
    print(f"[infer] running model: chunk={chunk_frames} f, overlap={overlap_frames} f")
    onset, note, contour = run_model_chunked(
        model, hcqt, device, chunk_frames, overlap_frames,
    )
    print(f"[infer] onset range:   [{onset.min():.3f}, {onset.max():.3f}]")
    print(f"[infer] note range:    [{note.min():.3f}, {note.max():.3f}]")
    print(f"[infer] contour range: [{contour.min():.3f}, {contour.max():.3f}]")

    # ---- post-process ----
    print("[infer] decoding notes ...")
    events = posteriorgram_to_notes(
        onset, note,
        onset_thr=cfg["onset_threshold"],
        frame_thr=cfg["frame_threshold"],
        min_frames=cfg["min_note_frames"],
        infer_onset_from_frame=cfg["infer_onset_from_frame"],
    )
    print(f"[infer] {len(events)} notes detected")

    # ---- write MIDI (with velocity mapping) ----
    events_to_midi(
        events,
        cfg["output_midi"],
        note_velocity_threshold=cfg.get("note_velocity_threshold", cfg["frame_threshold"]),
        max_velocity=cfg.get("max_velocity", 100),
        fixed_velocity=cfg.get("fixed_velocity", 80),
        use_note_prob_for_velocity=cfg.get("use_note_prob_for_velocity", True),
    )
    print(f"[infer] wrote MIDI: {cfg['output_midi']}")

    # ---- optionally save raw posteriorgrams ----
    if cfg["save_posteriors"]:
        Path(cfg["posteriors_npz"]).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cfg["posteriors_npz"],
            onset=onset.astype(np.float16),
            note=note.astype(np.float16),
            contour=contour.astype(np.float16),
            frame_hop_sec=HOP_LENGTH / SAMPLE_RATE,
            midi_min=MIDI_MIN,
        )
        print(f"[infer] wrote posteriorgrams: {cfg['posteriors_npz']}")


if __name__ == "__main__":
    main(CFG)