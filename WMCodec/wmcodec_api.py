
import os

# 与 audioseal_api 一致：关闭 torch.compile，兼容未装 C++ 编译器的 Windows。
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import sys
import io

# Windows 控制台默认编码可能不是 UTF-8，重包装以匹配原脚本的输出行为。
if hasattr(sys.stdout, "buffer"):
    try:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )
    except Exception:
        pass

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from scipy.io.wavfile import read as wav_read, write as wav_write

# WMCodec 的模型模块都位于本文件所在目录。把它加入搜索路径，
# 保证无论从哪个工作目录 import，都能找到 env / meldataset / models / watermark。
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import AttrDict
from meldataset import mel_spectrogram, MAX_WAV_VALUE
from models import Generator, Encoder, Quantizer
from watermark import (
    Random_watermark,
    Watermark_Encoder,
    Watermark_Decoder,
    sign_loss,
)

PathLike = Union[str, Path]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "save_model" / "g_00150000"

# 与原脚本保持一致的配置
MIN_DURATION_RATIO = 1.125  # 短于 1.125 秒的音频会被拒绝
BIT_NUM = 4                 # 水印为 4 位十六进制（每位取值 0~15）


class WMCodecAPI:
    """WMCodec 音频水印接口：进程内推理，可复用同一实例处理多个文件。"""

    def __init__(
        self,
        *,
        checkpoint_file: PathLike = DEFAULT_CHECKPOINT,
        device: str = "cuda",
    ) -> None:
        """
        checkpoint_file: 生成器权重 g_00150000 的路径；同目录须有 config.json。
        device: 推理设备，"cuda" 或 "cpu"；无显卡时自动回退到 cpu。
        初始化会读取配置、构建并加载 5 个子模型，处理多个文件时复用同一实例。
        """
        ckpt = Path(checkpoint_file).resolve(strict=True)
        config_file = ckpt.parent / "config.json"
        if not config_file.is_file():
            raise FileNotFoundError(f"配置文件不存在：{config_file}")

        self.device = torch.device(
            "cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )

        with open(config_file, "r", encoding="utf-8") as f:
            self.h = AttrDict(json.loads(f.read()))

        torch.manual_seed(self.h.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.h.seed)

        print(f"[WMCodec] 初始化模型，设备：{self.device}")
        print(f"[WMCodec] 读取配置：{config_file}")

        h = self.h
        self.generator = Generator(h).to(self.device)
        self.encoder = Encoder(h).to(self.device)
        self.quantizer_Audio = Quantizer(h, "Audio").to(self.device)
        self.watermark_encoder = Watermark_Encoder(h).to(self.device)
        self.watermark_decoder = Watermark_Decoder(h).to(self.device)

        print(f"[WMCodec] 加载权重：{ckpt}")
        state_dict_g = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.generator.load_state_dict(state_dict_g["generator"])
        self.encoder.load_state_dict(state_dict_g["encoder"])
        self.quantizer_Audio.load_state_dict(state_dict_g["quantizer_Audio"])
        self.watermark_encoder.load_state_dict(state_dict_g["watermark_encoder"])
        self.watermark_decoder.load_state_dict(state_dict_g["watermark_decoder"])
        del state_dict_g

        # 与原 inference() 一致：推理模式 + 去掉 weight norm
        self.generator.eval()
        self.generator.remove_weight_norm()
        self.encoder.eval()
        self.encoder.remove_weight_norm()
        self.watermark_encoder.eval()
        self.watermark_decoder.eval()

        self.sample_rate = int(h.sampling_rate)
        print("[WMCodec] 模型加载完成。")

    @staticmethod
    def _parse_sign(sign: Optional[Union[str, Sequence[int]]]) -> torch.Tensor | None:
        """把外部传入的写入值转成 (1, 4) 的 long tensor；None 表示随机生成。"""
        if sign is None:
            return None
        if isinstance(sign, str):
            s = sign.strip().replace(" ", "")
            if len(s) != BIT_NUM:
                raise ValueError(f"写入值字符串须为 {BIT_NUM} 位，例如 'a3f1'")
            digits = [int(ch, 16) for ch in s]
        else:
            digits = [int(x) for x in sign]
            if len(digits) != BIT_NUM:
                raise ValueError(f"写入值须包含 {BIT_NUM} 个数字")
            if any(not (0 <= d <= 15) for d in digits):
                raise ValueError("写入值每个数字须在 0~15 之间")
        return torch.tensor([digits], dtype=torch.long)

    def run_file(
        self,
        input_path: PathLike,
        output_path: PathLike,
        *,
        sign: Optional[Union[str, Sequence[int]]] = None,
        attack_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        对单个音频做编码重建 + 水印嵌入，保存带水印的重建音频并提取水印。

        - input_path : 输入 WAV，采样率须为配置的 24 kHz（与原脚本要求一致），时长 > 1.125 秒。
        - output_path: 输出 WAV 路径，父目录须已存在。
        - sign       : 写入值。None=随机生成（与原脚本一致）；也可传 4 位十六进制字符串
                       如 'a3f1' 或长度为 4、元素 0~15 的序列。
        - attack_name: 可选攻击名（如 'Noise-W35'），施加攻击后再提取以演示鲁棒性；
                       None=不攻击，直接对重建音频提取（写入值与提取值应一致）。

        返回 dict：
          - output_path   : 重建音频路径
          - sample_rate   : 采样率
          - write_sign    : 写入值（4 位十六进制字符串）
          - extracted_sign: 提取值（4 位十六进制字符串）
          - matched_bits  : 匹配位数（0~4）
          - accuracy      : 提取准确率 = matched_bits / 4
          - cross_entropy : 水印解码交叉熵
          - attack        : 本次施加的攻击名或 None
        """
        inp, out = Path(input_path), Path(output_path)
        if not inp.is_file():
            raise FileNotFoundError(f"输入音频不存在：{inp}")
        if out.suffix.lower() != ".wav":
            raise ValueError("输出路径必须以 .wav 结尾")
        if not out.parent.is_dir():
            raise FileNotFoundError(f"输出目录不存在：{out.parent}")

        sampling_rate, data = wav_read(str(inp))
        if sampling_rate != self.sample_rate:
            raise ValueError(
                f"输入音频采样率为 {sampling_rate} Hz，WMCodec 要求 {self.sample_rate} Hz；"
                "请先用工具转换为 24 kHz 单声道 WAV"
            )
        if len(data) / sampling_rate <= MIN_DURATION_RATIO:
            raise ValueError(
                f"输入音频时长须大于 {MIN_DURATION_RATIO} 秒，当前为 {len(data) / sampling_rate:.3f} 秒"
            )

        # 以下调用顺序与原 inference() 完全一致。
        data = data.astype("float32") / MAX_WAV_VALUE
        wav = torch.FloatTensor(data).to(self.device)
        y = wav.unsqueeze(0).unsqueeze(0)  # (1, 1, samples)

        with torch.no_grad():
            write = self._parse_sign(sign)
            if write is None:
                write = Random_watermark(1).to(self.device)  # (1, 4)
            else:
                write = write.to(self.device)

            sign_en = self.watermark_encoder(write)
            en_y = self.encoder(y, sign_en)
            q, loss_q, codes = self.quantizer_Audio(en_y)
            y_g_hat = self.generator(q)  # 含水印的重建音频

            # 保存重建音频（第 0 次、攻击前，与原脚本写出时机一致）
            audio = y_g_hat.squeeze()
            audio = audio * MAX_WAV_VALUE
            audio = audio.cpu().numpy().astype("int16")
            wav_write(str(out), self.sample_rate, audio)

            # 提取：可选施加攻击，再走 mel -> decoder（与原脚本同一条提取链路）
            y_extract = y_g_hat
            if attack_name:
                from watermark import attack as apply_attack

                y_extract, _ = apply_attack(
                    y_g_hat, [(attack_name, 1.0)]
                )

            y_mel = mel_spectrogram(
                y_extract.squeeze(1),
                self.h.n_fft,
                self.h.num_mels,
                self.h.sampling_rate,
                self.h.hop_size,
                self.h.win_size,
                self.h.fmin,
                self.h.fmax_for_loss,
            )
            sign_score, sign_g_hat = self.watermark_decoder(y_mel)
            ce = sign_loss(sign_score, write)

            matched = sum(
                1 for i in range(BIT_NUM) if write[0][i].item() == sign_g_hat[0][i].item()
            )

        def to_hex(t: torch.Tensor) -> str:
            return "".join(f"{int(v):x}" for v in t.reshape(-1).tolist())

        return {
            "output_path": str(out),
            "sample_rate": self.sample_rate,
            "write_sign": to_hex(write),
            "extracted_sign": to_hex(sign_g_hat),
            "matched_bits": matched,
            "accuracy": matched / BIT_NUM,
            "cross_entropy": float(ce.item()),
            "attack": attack_name,
        }
