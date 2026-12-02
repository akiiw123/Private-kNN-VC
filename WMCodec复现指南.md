# WMCodec 复现指南（纯音频，Windows + PyCharm）

论文：*WMCodec: End-to-End Neural Speech Codec with Deep Watermarking for Authenticity Verification*（ICASSP 2025）  
官方仓库：<https://github.com/zjzser/WMCodec>  
复现目标：固定权重+配置，跑通「编码→重建→水印嵌入→攻击→提取」，交付重建音频、写入值、提取值，记录配置/设备/耗时。**不要求训练、不要求 TFG。**

---

## 第 1 步：解压项目

1. 把 `WMCodec.zip` 解压到一个好找的位置，比如 `C:\Users\tzx131\PycharmProjects\WMCodec`（解压后文件夹叫 `WMCodec`）。
2. 用 PyCharm 打开这个文件夹：**File → Open → 选中 WMCodec 文件夹 → Open**。

> 解释器沿用之前 AudioSeal 那套（系统 Python 3.12，里面已有 torch/torchaudio/soundfile）。如果 PyCharm 问用哪个解释器，选之前那个能跑 AudioSeal 的解释器。

## 第 2 步：装精简依赖

大部分依赖你已经装过了，只需补装几个小的。用 PyCharm 的图形界面装：

**File → Settings → Project → Python Interpreter → 点"+"**，依次搜索并安装（配合之前说的清华源，装不上就在设置左上角搜 `repository` 加源）：

| 包名        | 说明                            |
| --------- | ----------------------------- |
| `librosa` | 音频处理（会自动带上 numpy/scipy/numba） |
| `einops`  | 张量变换                          |

> 官方那个 `requirements.txt` **不要用**——它写死了 `torch==1.13.0` 等老版本，和你现在的 Python 3.12 不兼容，会装崩。我已在项目里放了 `requirements_min.txt` 作参考，但用上面的图形界面装 `librosa` + `einops` 两个即可。

## 第 3 步：下载权重（关键，只下 2 个文件）

用**浏览器**打开下面链接下载（国内镜像，直连 huggingface 会超时）：

1. **生成器权重**（489 MB，必需）：
   ```
   https://hf-mirror.com/zjzser/WMCodec/resolve/main/save_model/g_00150000
   ```
2. **配置文件**（很小，必需）：
   ```
   https://hf-mirror.com/zjzser/WMCodec/resolve/main/save_model/config.json
   ```

> **不用下载** `do_00150000`（1.83 GB）——那是判别器，只在训练时用，推理用不到。

下载后，把这两个文件放进项目的 `save_model` 文件夹（没有就新建）：

```
WMCodec/
└── save_model/
    ├── g_00150000        ← 重命名为这个名字（不带扩展名）
    └── config.json       ← 保持这个名字
```

**注意**：浏览器下载时可能自动加 `.pth` 或其他后缀，请手动去掉，确保文件名正好是 `g_00150000` 和 `config.json`。

## 第 4 步：准备输入音频

我已经在项目里放好一条测试音频：`test_wavs/demo.wav`（24 kHz、单声道、4 秒）。

> 脚本要求音频 **24 kHz 采样率**、时长 >1.125 秒。如果你想用自己的音频，必须用工具转成 24 kHz 单声道 WAV 再放进 `test_wavs/`。

## 第 5 步：修改推理脚本的路径

用 PyCharm 打开 `inference-at.py`，拖到最底部的 `main()` 函数，找到这三行：

```python
parser.add_argument('--input_wavs_dir', default='')
parser.add_argument('--output_dir', default='')
parser.add_argument('--checkpoint_file', default='')
```

把 `default=''` 改成实际路径（用相对路径即可，因为从项目根目录运行）：

```python
parser.add_argument('--input_wavs_dir', default='test_wavs')
parser.add_argument('--output_dir', default='outputs')
parser.add_argument('--checkpoint_file', default='save_model/g_00150000')
```

> 原理：脚本会从 `checkpoint_file` 所在目录（`save_model/`）自动读取 `config.json`，所以第 3 步两个文件必须放一起。

顺便确认脚本顶部这几行是我改好的兼容版本（项目里已经是）：

```python
checkpoint_dict = torch.load(filepath, map_location=device, weights_only=False)
```

## 第 6 步：运行

在 `inference-at.py` 上 **右键 → Run**。

- **首次运行**会加载 489 MB 权重，慢一点；
- 脚本对每条音频做 **10 次随机水印嵌入 + 7 种攻击测试**（CLP、重采样、加噪、缩放、回声、低通等），CPU 上可能跑 **几分钟**，耐心等；
- 控制台会打印每次的水印写入值 `sign`、提取值 `predict_sign`、交叉熵，最后是一张各攻击下的检出率统计表。

预期看到类似：

```
audio_id: 0 sign_id: 0 sign: tensor([[ 3, 11,  7, 15]]) clip: N Opera: CLP cross_entropy: 0.0xxx predict_sign: tensor([[ 3, 11,  7, 15]])
...
total stastic / ACC:
Opera CLP ... value ~1.0
Opera Noise-W35 ... value ~0.9x
```

## 第 7 步：截图保存证据（对应评分项）

1. **重建音频**：`outputs/demo.wav`（编码重建后含水印的音频）——保存，可试听；
2. **写入值 / 提取值**：控制台的 `sign` 和 `predict_sign` 行——截图；
3. **攻击检出率统计表**：控制台最后的 `ACC` 表——截图（这是"鲁棒性验证"的直接证据，也是加分项）；
4. **记录**：设备（CPU/GPU）、耗时、配置文件（`config.json`）、权重文件（`g_00150000`）——写进实验记录表。

---

## 常见问题

| 现象                                    | 解决                                                    |
| ------------------------------------- | ----------------------------------------------------- |
| `ModuleNotFoundError: librosa/einops` | 回第 2 步装依赖                                             |
| `numba` / `numpy` 版本冲突                | 装 librosa 时让它自动装配套的 numpy/numba，不要单独指定老版本             |
| `torch.load` 报错                       | 确认第 5 步那行有 `weights_only=False`（项目里已改好）               |
| `FileNotFoundError: config.json`      | 第 3 步 config.json 没放进 `save_model/`，或 checkpoint 路径写错 |
| 音频被跳过（length is ...）                  | 音频太短（<1.125 秒），换长一点的                                  |
| 下载权重卡住                                | 确认用 hf-mirror.com 镜像；489 MB 较大，耐心等，或用下载工具             |
| 除零错误 `division by zero`               | 某攻击类型样本数为 0（随机导致），重跑一次通常就好                            |

---

## 交付物清单（对照分工文档）

- ✅ 重建音频：`outputs/demo.wav`
- ✅ 水印写入值 `sign` / 提取值 `predict_sign`：控制台截图
- ✅ 攻击鲁棒性检出率：控制台 ACC 表截图
- ✅ 实验记录：配置文件、权重、设备、耗时
- ⬜ 封装成接口接入 Gradio（跑通后做，和 AudioSeal 一样）
