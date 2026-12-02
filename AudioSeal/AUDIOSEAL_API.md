# AudioSeal Python API

`audioseal_api.AudioSealAPI` 提供进程内的音频水印「嵌入 / 检测」文件接口，风格与 `knnvc_api.PrivateKnnVC` 对齐。从项目根目录启动 Python，并按下方说明准备依赖与本地模型权重。

> 对应论文：*Proactive Detection of Voice Cloning with Localized Watermarking*（ICML 2024）

```python
from pathlib import Path
import torch
from audioseal_api import AudioSealAPI

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model = AudioSealAPI(device="cuda" if torch.cuda.is_available() else "cpu")
model.embed_file("input.wav", output_dir / "watermarked.wav")
result = model.detect_file(output_dir / "watermarked.wav")
print(result)
```

## 依赖与准备

| 依赖                     | 说明                                         |
| ---------------------- | ------------------------------------------ |
| `torch` / `torchaudio` | 推理框架                                       |
| `audioseal`            | 官方库（`pip install audioseal`），会带入 torch 等依赖 |
| `soundfile`            | 音频读写后端，**必须安装**（`pip install soundfile`）   |

**模型权重**（首次需放到本地缓存，之后自动读取，无需联网）：

缓存目录：`C:\Users\<用户名>\.cache\audioseal\`（即 `~/.cache/audioseal`）

| 文件                         | 内容                     | 正确大小                   |
| -------------------------- | ---------------------- | ---------------------- |
| `0f195d476dd87ca1bd7b09e6` | 生成器 generator_base.pth | 58,805,980 字节（约 56 MB） |
| `94c8df0b1d5ea8e45af4c884` | 检测器 detector_base.pth  | 34,667,641 字节（约 33 MB） |

> 文件名是官方程序按 URL 计算的哈希值，**没有扩展名**，请勿改动。下载镜像：  
> `https://hf-mirror.com/facebook/audioseal/resolve/main/generator_base.pth`  
> `https://hf-mirror.com/facebook/audioseal/resolve/main/detector_base.pth`

> `audioseal_api.py` 顶部已自动设置 `NO_TORCH_COMPILE=1`，无需再配置环境变量；这样在未安装 Visual Studio C++ 编译器的 Windows 机器上也能运行。

## 初始化

```python
AudioSealAPI(*, device="cuda")
```

| 参数       | 含义                                                                |
| -------- | ----------------------------------------------------------------- |
| `device` | 推理设备。有 NVIDIA 显卡用 `"cuda"`，否则传 `"cpu"`；无显卡时传 `"cuda"` 会自动回退到 CPU。 |

初始化会加载生成器与检测器权重，处理多个文件时可复用同一个实例。

## 嵌入水印

```python
embed_file(input_path: str | Path, output_path: str | Path, *, strength: float = 1.0) -> Path
```

- 读取输入音频，嵌入 16 位水印，保存为 WAV，返回输出路径。
- `output_path` 必须以 `.wav` 结尾，父目录须已存在。
- `strength` 为水印强度，默认 `1.0`（与官方示例一致）；值越大水印越强、越可能影响听感。
- 多声道输入会自动转为单声道。

| 异常                  | 触发条件              |
| ------------------- | ----------------- |
| `FileNotFoundError` | 输入音频不存在，或输出父目录不存在 |
| `ValueError`        | 输出路径不是 `.wav` 结尾  |

## 检测水印

```python
detect_file(input_path: str | Path, *, message_threshold: float = 0.5,
            detection_threshold: float = 0.5) -> Dict[str, Any]
```

- 检测音频是否含水印，并尝试提取 16 位消息。返回 `dict`：

| 字段               | 类型      | 含义                                             |
| ---------------- | ------- | ---------------------------------------------- |
| `probability`    | `float` | 存在水印的概率，范围 0~1                                 |
| `is_watermarked` | `bool`  | 是否判定为含水印（`probability >= detection_threshold`） |
| `message_bits`   | `str`   | 提取出的 16 位二进制消息                                 |

- `detection_threshold` 默认 `0.5`，可按需调整判定严格度。

实测示例输出：

```python
model.detect_file("outputs/watermarked.wav")
# {'probability': 1.0, 'is_watermarked': True, 'message_bits': '0111010001111000'}

model.detect_file("test.wav")   # 未嵌入水印的原音
# {'probability': 0.0036, 'is_watermarked': False, 'message_bits': '0110111110110100'}
```

| 异常                          | 触发条件            |
| --------------------------- | --------------- |
| `FileNotFoundError`         | 输入音频不存在         |
| `soundfile.LibsndfileError` | 输入音频文件损坏或格式无法识别 |

## Gradio 接入要点

`app.py` 中仿照 `PrivateKnnVC` 的写法即可：

```python
from audioseal_api import AudioSealAPI

model = None

def get_model():
    global model
    if model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AudioSealAPI(device=device)
    return model

def embed_audio(audio_path):
    out = OUTPUT_DIR / f"watermarked_{uuid.uuid4().hex}.wav"
    get_model().embed_file(audio_path, out)
    return str(out), str(out)          # 分别给 Audio 和 File 组件

def detect_audio(audio_path):
    info = get_model().detect_file(audio_path)
    return f"水印概率：{info['probability']:.4f}；判定：{info['is_watermarked']}"
```

事件绑定：

```python
embed_btn.click(fn=embed_audio, inputs=[audio_in], outputs=[out_audio, out_file])
detect_btn.click(fn=detect_audio, inputs=[audio_in], outputs=[detect_status])
```

将上述回调与组件按同样方式加入你现有的 `app.py` 即可，页面风格保持与 Private kNN-VC 一致。
