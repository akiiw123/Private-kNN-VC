# WMCodec Python API

`wmcodec_api.WMCodecAPI` 提供进程内的「编码 → 重建 → 水印嵌入 → 提取」文件接口，风格与 `knnvc_api.PrivateKnnVC`、`audioseal_api.AudioSealAPI` 对齐，对应前端操作名 `wmcodec.run`。

> 对应论文：*WMCodec: End-to-End Neural Speech Codec with Deep Watermarking for Authenticity Verification*（ICASSP 2025）

**这是新增的封装层，原论文脚本 `inference-at.py` 未改动。** 核心算法（模型构造、编码/量化/重建、mel 提取）与 `inference-at.py` 完全一致；原脚本的「70 次随机攻击统计」简化为单次推理以便前端实时调用，攻击鲁棒性 ACC 表仍由 `inference-at.py` 单独产出作为实验证据。

## 目录结构

`wmcodec_api.py` 依赖同目录的模型模块，请把整个 `WMCodec/` 文件夹放进仓库，从该文件夹内调用：

```
Private-KNN-VC/
├── wmcodec/                      ← 整个 WMCodec 文件夹
│   ├── wmcodec_api.py            ← 本 API
│   ├── inference-at.py           ← 原论文复现脚本（产出 ACC 表）
│   ├── models.py  watermark.py  meldataset.py  env.py  ...
│   ├── config.json
│   ├── requirements_min.txt
│   └── save_model/
│       ├── g_00150000            ← 权重（489 MB，不入库，按指南下载）
│       └── config.json
└── app.py                        ← 前端
```

```python
from wmcodec.wmcodec_api import WMCodecAPI
```

> 若把 `wmcodec/` 加入 `sys.path`，也可直接 `from wmcodec_api import WMCodecAPI`。

## 依赖与准备

- Python 3.10+、PyTorch / torchaudio、以及 `librosa`、`einops`、`scipy`、`numpy`（`pip install librosa einops`，或见 `requirements_min.txt`）。
- 注意：`requirements.txt` 是官方训练用依赖，写死了旧版 torch，**不要用它**；用上面的精简依赖。
- 模型权重 `g_00150000`（489 MB）和 `config.json` 放在 `wmcodec/save_model/`，下载方式见 `WMCodec复现指南.md`（hf-mirror 镜像）。
- 已内置 `meldataset.py` 的 STFT 兼容修复（新版 PyTorch `torch.stft` 返回复数），无需再改。

## 初始化

```python
WMCodecAPI(*, checkpoint_file="save_model/g_00150000", device="cuda")
```

| 参数                | 含义                                                          |
| ----------------- | ----------------------------------------------------------- |
| `checkpoint_file` | 权重路径，默认取本文件同目录的 `save_model/g_00150000`；同目录须有 `config.json` |
| `device`          | `"cuda"` 或 `"cpu"`；无显卡时自动回退 CPU                             |

初始化会读取配置、构建并加载 5 个子模型（Generator / Encoder / Quantizer / Watermark_Encoder / Watermark_Decoder），处理多个文件时复用同一实例。

## 运行一次编解码与提取

```python
run_file(input_path, output_path, *, sign=None, attack_name=None) -> Dict[str, Any]
```

- `input_path`：输入 WAV，**采样率必须为 24 kHz**（与原脚本要求一致），**时长须 > 1.125 秒**；否则抛 `ValueError`。
- `output_path`：输出 WAV，父目录须已存在。
- `sign`：写入值。`None` = 随机生成（与原脚本一致）；也可传 4 位十六进制字符串如 `"a3f1"`，或长度为 4、元素 0~15 的序列。
- `attack_name`：可选攻击名，施加攻击后再提取以演示鲁棒性；`None` = 不攻击，直接对重建音频提取（此时写入值与提取值应一致）。可选值：`CLP`、`RSP-90`、`Noise-W35`、`SS-01`、`AS-90`、`EA-0301`、`LP5000`。

返回 `dict`：

| 字段               | 类型            | 含义                         |
| ---------------- | ------------- | -------------------------- |
| `output_path`    | `str`         | 带水印的重建音频路径                 |
| `sample_rate`    | `int`         | 采样率（24000）                 |
| `write_sign`     | `str`         | 写入值，4 位十六进制字符串             |
| `extracted_sign` | `str`         | 提取值，4 位十六进制字符串             |
| `matched_bits`   | `int`         | 匹配位数（0~4）                  |
| `accuracy`       | `float`       | 提取准确率 = `matched_bits / 4` |
| `cross_entropy`  | `float`       | 水印解码交叉熵                    |
| `attack`         | `str \| None` | 本次施加的攻击名                   |

示例：

```python
api = WMCodecAPI(device="cuda")
r = api.run_file("input.wav", "outputs/recon.wav", sign="a3f1")
# {'output_path': 'outputs/recon.wav', 'sample_rate': 24000,
#  'write_sign': 'a3f1', 'extracted_sign': 'a3f1',
#  'matched_bits': 4, 'accuracy': 1.0, 'cross_entropy': 0.0003, 'attack': None}
```

## Gradio 接入要点

```python
from wmcodec.wmcodec_api import WMCodecAPI

wm_model = None

def get_wm_model():
    global wm_model
    if wm_model is None:
        wm_model = WMCodecAPI(device="cuda" if torch.cuda.is_available() else "cpu")
    return wm_model

def run_wmcodec(audio_path):
    out = OUTPUT_DIR / f"wmcodec_{uuid.uuid4().hex}.wav"
    info = get_wm_model().run_file(audio_path, out)
    status = (f"写入值 {info['write_sign']} → 提取值 {info['extracted_sign']}；"
              f"匹配 {info['matched_bits']}/4，准确率 {info['accuracy']:.0%}")
    return str(out), str(out), status   # Audio, File, Text
```

前端上传的音频若非 24 kHz，需先转采样率（如用 `ffmpeg -ar 24000 -ac 1`）再传给 `run_file`，或在上传组件处约束为 24 kHz 单声道 WAV。

## 实验证据（ACC 表）

攻击鲁棒性统计表由原脚本产出：在 `wmcodec/` 下运行 `python inference-at.py`（先按 `WMCodec复现指南.md` 配置 `main()` 里的三个路径参数），控制台最后会打印 No CLIP / Yes CLIP 两种情形、7 种攻击下的水印检出率（ACC）表——截图作为评分证据。
