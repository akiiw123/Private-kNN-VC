
import os

# 关键：必须在导入 audioseal 之前设置，关闭 torch.compile。
# Windows 未安装 Visual Studio C++ 编译器时，torch.compile 会报 "cl is not found"。
os.environ.setdefault("NO_TORCH_COMPILE", "1")

from pathlib import Path
from typing import Any, Dict, Union

import soundfile as sf
import torch
from audioseal import AudioSeal

PathLike = Union[str, Path]


class AudioSealAPI:
    """AudioSeal 音频水印接口：进程内推理，可复用同一实例处理多个文件。"""

    def __init__(self, *, device: str = "cuda"):
        """
        device: 推理设备，"cuda" 或 "cpu"。无显卡时自动回退到 cpu。
        初始化会加载生成器和检测器权重（需已缓存到 ~/.cache/audioseal）。
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"[AudioSeal] 初始化模型，设备：{self.device}")
        self.generator = (
            AudioSeal.load_generator("audioseal_wm_16bits").to(self.device).eval()
        )
        self.detector = (
            AudioSeal.load_detector("audioseal_detector_16bits").to(self.device).eval()
        )
        print("[AudioSeal] 生成器与检测器加载完成。")

    @staticmethod
    def _load_wav(path: PathLike):
        """用 soundfile 读音频，转成模型需要的 (channels, samples) tensor。"""
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T).contiguous()  # (samples, channels) -> (channels, samples)
        if wav.shape[0] > 1:                         # 多声道转单声道
            wav = wav.mean(dim=0, keepdim=True)
        return wav, sr

    def embed_file(
        self, input_path: PathLike, output_path: PathLike, *, strength: float = 1.0
    ) -> Path:
        """
        给音频嵌入水印并保存。
        - output_path 须以 .wav 结尾，父目录须已存在。
        - strength 为水印强度，默认 1.0（与官方示例一致）。
        - 返回输出文件路径。
        """
        inp, out = Path(input_path), Path(output_path)
        if not inp.is_file():
            raise FileNotFoundError(f"输入音频不存在：{inp}")
        if out.suffix.lower() != ".wav":
            raise ValueError("输出路径必须以 .wav 结尾")
        if not out.parent.is_dir():
            raise FileNotFoundError(f"输出目录不存在：{out.parent}")

        wav, sr = self._load_wav(inp)
        audios = wav.unsqueeze(0).to(self.device)  # (1, channels, samples)
        with torch.no_grad():
            watermark = self.generator.get_watermark(audios)
            watermarked = audios + strength * watermark

        data = watermarked.squeeze(0).cpu().numpy().T  # (samples, channels)
        sf.write(str(out), data, sr)
        return out

    def detect_file(
        self,
        input_path: PathLike,
        *,
        message_threshold: float = 0.5,
        detection_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        检测音频中的水印。返回 dict：
          - probability: 存在水印的概率（0~1）
          - is_watermarked: 是否判定为含水印（概率 >= detection_threshold）
          - message_bits: 提取出的 16 位消息（01 字符串）
        """
        inp = Path(input_path)
        if not inp.is_file():
            raise FileNotFoundError(f"输入音频不存在：{inp}")

        wav, sr = self._load_wav(inp)
        audios = wav.unsqueeze(0).to(self.device)
        with torch.no_grad():
            result, message = self.detector.detect_watermark(
                audios, sample_rate=sr, message_threshold=message_threshold
            )
        prob = float(result.reshape(-1)[0].item())
        bits = "".join(str(int(b)) for b in message.reshape(-1).tolist())
        return {
            "probability": prob,
            "is_watermarked": prob >= detection_threshold,
            "message_bits": bits,
        }
