# VoiceGuard Python API

`knnvc_api.PrivateKnnVC` 提供进程内的文件推理接口。从仓库根目录启动 Python，并按 [README](README.md) 安装依赖和准备本地模型文件。

```python
from pathlib import Path

import torch

from knnvc_api import PrivateKnnVC

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)
model = PrivateKnnVC(device="cuda" if torch.cuda.is_available() else "cpu")
result = model.anonymize_file("local-input.wav", output_dir / "example.wav", target_idx=0)
print(result)
```

## 初始化

```python
PrivateKnnVC(*, device="cuda", dur_w=0.3, n_clusters=16)
```

| 参数 | 含义 |
| --- | --- |
| `device` | 推理设备。默认 `"cuda"`，CPU 调用需指定 `"cpu"`。 |
| `dur_w` | 预测音素时长的插值权重，取值范围为 0 到 1（含端点）。 |
| `n_clusters` | 每个音素的目标特征聚类数，须为非负整数。设为 0 时使用未聚类特征。 |

初始化会加载权重和目标特征。处理多个文件时可复用同一个实例。

## 文件推理

```python
anonymize_file(input_path: str | Path, output_path: str | Path, *, target_idx: int = 0) -> Path
```

- 输入必须存在。16 kHz 单声道 WAV 由 TorchAudio 直接读取。其他可解码的输入由 FFmpeg 转为 16 kHz 单声道，WAV 输入会先尝试由 TorchAudio 读取。
- 输出路径须以 `.wav` 结尾，父目录须已存在且所在文件系统支持硬链接。方法将完整输出发布到该路径，返回对应的 `Path`，并保留调用时指定的相对或绝对形式。
- `target_idx` 从 0 开始，范围由载入的目标特征数量决定。使用 README 布局中的四个预设目标时，有效索引为 0 到 3。

| 异常 | 触发条件 |
| --- | --- |
| `RuntimeError` | 从仓库根目录以外初始化。 |
| `ValueError` | 时长权重、聚类数、目标索引或输出扩展名不符合接口要求。 |
| `FileNotFoundError` | 输入或输出父目录不存在，或初始化缺少本地模型文件。 |
| `FileExistsError` | 输出路径已存在，包括符号链接。重复运行示例时请使用新的输出文件名。 |
| `subprocess.CalledProcessError` | FFmpeg 转码失败。 |

音频解码、模型加载和文件系统操作也可能直接抛出各自的底层异常。
