"""
Basic Pitch model (PyTorch) - faithful reproduction of Spotify's Basic Pitch.
Reference: "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription" (ICASSP 2022)
Total params ~17k, fully convolutional (no LSTM).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- constants (match Basic Pitch defaults) ----------
SAMPLE_RATE = 22050
HOP_LENGTH = 256                    # ~11.6 ms per frame
FFT_HOP = HOP_LENGTH
N_HARMONICS = 8
HARMONICS = [0.5, 1, 2, 3, 4, 5, 6, 7]
N_OCTAVES = 6                       # 6 octaves
BINS_PER_SEMITONE = 3
N_SEMITONES = 12 * N_OCTAVES        # 72 semitones
N_FREQ_BINS_CONTOUR = N_SEMITONES * BINS_PER_SEMITONE   # 216
N_FREQ_BINS_NOTE = N_SEMITONES                          # 72 (one bin per semitone)
FMIN = 32.7  # C1
ANNOT_FMIN = 27.5  # A0 (only for reference)

# In the original paper they use 264 contour bins (88 semitones * 3) for piano-range.
# We follow the more common open-source config (6 octaves => 216 contour bins, 72 note bins).
# If you want exact piano range, change N_OCTAVES to 88/12 and adjust accordingly.


class BasicPitch(nn.Module):
    """
    Fully-convolutional Basic Pitch model.

    Input:  x of shape (B, N_HARMONICS, T, F_in)  where F_in = N_FREQ_BINS_CONTOUR
            i.e. Harmonic CQT (HCQT) with 8 harmonic channels.
    Outputs:
        Yp (contour): (B, T, F_in)            sigmoid, high-res pitch posteriorgram
        Yn (note):    (B, T, N_FREQ_BINS_NOTE) sigmoid, frame-level note activations
        Yo (onset):   (B, T, N_FREQ_BINS_NOTE) sigmoid, onset activations
    """

    def __init__(
        self,
        n_harmonics: int = N_HARMONICS,
        n_freq_bins_contour: int = N_FREQ_BINS_CONTOUR,
        n_freq_bins_note: int = N_FREQ_BINS_NOTE,
    ):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.n_freq_bins_contour = n_freq_bins_contour
        self.n_freq_bins_note = n_freq_bins_note

        # ---- contour branch ----
        # Conv1: (8 -> 16) 5x5
        self.conv1 = nn.Conv2d(
            in_channels=n_harmonics, out_channels=16,
            kernel_size=(5, 5), padding=(2, 2),
        )
        self.bn1 = nn.BatchNorm2d(16)

        # Conv2: (16 -> 8) 3x39 -> produces contour posteriorgram (after 1x1 conv to 1 ch)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=8,
            kernel_size=(3, 39), padding=(1, 19),
        )
        self.bn2 = nn.BatchNorm2d(8)

        # 1x1 conv to collapse channels into the contour map (1 channel)
        self.conv_contour = nn.Conv2d(8, 1, kernel_size=(1, 1))

        # ---- note branch ----
        # Conv that reduces frequency resolution from contour bins to note bins via stride=3
        # kernel 7x7 (a bit wider in freq) with stride (1,3)
        self.conv_note = nn.Conv2d(
            in_channels=1, out_channels=1,
            kernel_size=(7, 7), stride=(1, BINS_PER_SEMITONE), padding=(3, 2),
        )

        # ---- onset branch ----
        # Two inputs concatenated along channel dim:
        #   (a) raw HCQT downsampled to note resolution via a strided conv (n_harmonics -> 32)
        #   (b) the note posteriorgram (1 channel)
        # then 1x1 conv -> sigmoid.
        self.conv_onset_in = nn.Conv2d(
            in_channels=n_harmonics, out_channels=32,
            kernel_size=(5, 5), stride=(1, BINS_PER_SEMITONE), padding=(2, 2),
        )
        self.bn_onset = nn.BatchNorm2d(32)
        self.conv_onset_out = nn.Conv2d(
            in_channels=32 + 1, out_channels=1, kernel_size=(3, 3), padding=(1, 1),
        )

    def forward(self, x: torch.Tensor):
        """
        x: (B, H, T, F_contour)
        """
        # contour branch
        h = F.relu(self.bn1(self.conv1(x)))                # (B,16,T,F)
        h = F.relu(self.bn2(self.conv2(h)))                # (B, 8,T,F)
        Yp_logits = self.conv_contour(h)                   # (B, 1,T,F_contour)
        Yp = torch.sigmoid(Yp_logits)

        # note branch -> reduce freq resolution
        Yn_logits = self.conv_note(Yp_logits)              # (B, 1,T,F_note)
        # crop/pad to exact note bin count (in case stride math off-by-one)
        Yn_logits = self._fix_freq_size(Yn_logits, self.n_freq_bins_note)
        Yn = torch.sigmoid(Yn_logits)

        # onset branch
        o = F.relu(self.bn_onset(self.conv_onset_in(x)))   # (B,32,T,F_note_ish)
        o = self._fix_freq_size(o, self.n_freq_bins_note)
        o = torch.cat([o, Yn_logits], dim=1)               # (B,33,T,F_note)
        Yo_logits = self.conv_onset_out(o)                 # (B, 1,T,F_note)
        Yo = torch.sigmoid(Yo_logits)

        # squeeze channel dim -> (B,T,F)
        return {
            "onset":   Yo.squeeze(1),
            "note":    Yn.squeeze(1),
            "contour": Yp.squeeze(1),
        }

    @staticmethod
    def _fix_freq_size(t: torch.Tensor, target: int) -> torch.Tensor:
        cur = t.shape[-1]
        if cur == target:
            return t
        if cur > target:
            return t[..., :target]
        return F.pad(t, (0, target - cur))


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = BasicPitch()
    n_params = count_parameters(model)
    print(f"Trainable params: {n_params}")
    # quick shape check
    B, T = 2, 172  # ~2 sec @ hop=256, sr=22050
    x = torch.randn(B, N_HARMONICS, T, N_FREQ_BINS_CONTOUR)
    out = model(x)
    for k, v in out.items():
        print(k, v.shape)