"""File-based inference for the Private kNN-VC demo."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torchaudio

from demo_model import Converter


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000


class PrivateKnnVC:
    def __init__(
        self,
        *,
        device: str = "cuda",
        dur_w: float = 0.3,
        n_clusters: int = 16,
    ) -> None:
        if Path.cwd().resolve() != PROJECT_ROOT:
            raise RuntimeError(f"Initialize PrivateKnnVC from {PROJECT_ROOT}")
        if not 0 <= dur_w <= 1:
            raise ValueError("dur_w must be between 0 and 1")
        if n_clusters < 0:
            raise ValueError("n_clusters must be non-negative")

        self.device = device
        self.model = Converter(device, dur_w, n_clusters)
        # The unclustered model stores a list of per-phone tensors per speaker.
        if n_clusters == 0:
            self.model.target_feats = [
                [phone.to(device) for phone in speaker]
                for speaker in self.model.target_feats
            ]
        else:
            self.model.target_feats = [
                speaker.to(device) for speaker in self.model.target_feats
            ]

    def anonymize_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        target_idx: int = 0,
    ) -> Path:
        """Anonymize one audio file and save a new mono 16 kHz WAV."""
        if not 0 <= target_idx < len(self.model.target_feats):
            raise ValueError("target_idx is outside the available speaker range")

        source = Path(input_path).resolve(strict=True)
        destination = Path(output_path)
        if destination.suffix.lower() != ".wav":
            raise ValueError("output_path must have a .wav extension")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)

        # Stage the WAV beside its destination so publishing stays on one volume.
        with TemporaryDirectory(dir=destination.parent) as directory:
            workspace = Path(directory)
            audio = self._load_audio(source, workspace)
            converted = self.model.run(audio.to(self.device), target_idx)
            staged = workspace / "anonymized.wav"
            torchaudio.save(
                str(staged), converted.detach().cpu().reshape(1, -1), SAMPLE_RATE
            )
            # A hard link publishes the completed file without replacing a name.
            os.link(staged, destination)
        return destination

    @staticmethod
    def _load_audio(source: Path, workspace: Path):
        if source.suffix.lower() == ".wav":
            audio, sample_rate = torchaudio.load(str(source))
            if sample_rate == SAMPLE_RATE and audio.shape[0] == 1:
                return audio

        from imageio_ffmpeg import get_ffmpeg_exe

        prepared = workspace / "input.wav"
        subprocess.run(
            [
                get_ffmpeg_exe(), "-i", str(source), "-ac", "1",
                "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(prepared),
            ],
            check=True,
        )
        audio, _ = torchaudio.load(str(prepared))
        return audio
