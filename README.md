# VoiceGuard — 语音隐私保护与水印验证平台

**VoiceGuard** 是一个基于深度学习的语音隐私保护与真实性验证平台，集成 Private kNN-VC、AudioSeal 和 WMCodec 三种模型，实现语音匿名化、音频水印嵌入与检测，以及编解码过程中的水印鲁棒性验证。

项目采用 Gradio 构建交互式 Web 界面，支持音频上传、模型处理、结果试听和文件下载。

---

## 1. 项目介绍

随着语音合成和语音克隆技术的发展，语音数据中的个人身份信息面临着越来越多的隐私风险。VoiceGuard 尝试结合语音匿名化与音频水印技术，为语音数据提供隐私保护和真实性验证能力。

项目主要包含三个功能模块：

### 1.1 Private kNN-VC：语音匿名化

基于 Private kNN-VC 实现说话人音色转换。

主要功能：
- 上传原始语音文件。
- 选择预设目标说话人。
- 将输入语音转换为目标说话人的音色。
- 生成匿名化后的音频文件。
- 支持在线试听和下载。

当前提供四个预设目标说话人：

| 索引 | 对应 LibriTTS 说话人 | 性别 |
|---|---|---|
| 0 | 7585 | 女 |
| 1 | 6967 | 女 |
| 2 | 6077 | 男 |
| 3 | 517 | 男 |

### 1.2 AudioSeal：音频水印嵌入与检测

基于 AudioSeal 实现音频水印处理。

主要功能：
- 上传待处理音频。
- 设置水印嵌入强度。
- 将水印嵌入音频。
- 生成带水印的音频文件。
- 检测音频是否包含水印。
- 输出水印概率、检测结果和提取的消息位。

### 1.3 WMCodec：音频编解码与水印验证

基于 WMCodec 实现神经音频编解码和水印鲁棒性验证。

主要功能：
- 上传待处理音频。
- 输入待写入的水印信息。
- 选择不同的音频攻击类型。
- 执行音频编解码与重建。
- 提取并验证水印。
- 输出写入水印、提取水印、匹配位数、准确率和 Cross Entropy。

支持的攻击类型：

- CLP
- RSP-90
- Noise-W35
- SS-01
- AS-90
- EA-0301
- LP5000

---

## 2. 项目结构

```text
VoiceGuard/
│
├── app_integrated.py          # 三模型整合版前端
├── app.py                     # 原始 kNN-VC 前端
├── knnvc_api.py               # Private kNN-VC 接口
├── demo_model.py              # 模型推理相关代码
├── hifigan.py                 # HiFi-GAN 相关代码
│
├── AudioSeal/
│   ├── audioseal_api.py       # AudioSeal 接口
│   └── ...                    # 模型相关代码
│
├── WMCodec/
│   ├── wmcodec_api.py         # WMCodec 接口
│   ├── config.json            # 模型配置
│   ├── models.py
│   ├── watermark.py
│   ├── meldataset.py
│   ├── modules/
│   └── quantization/
│
├── private_knnvc/             # Private kNN-VC 模型代码
├── wavlm/                     # WavLM 相关代码
├── train_predictors/          # 预测器训练代码
├── vpc2024/                   # VPC 评测相关文件
│
├── create_samples.ipynb
├── demo.ipynb
├── demo_model.py
├── test_api.py
│
├── requirements.txt
├── .gitignore
├── README.md
├── API.md
└── LICENSE.txt
```

说明：

模型权重文件不随普通源码仓库提交，需要按照各模型的要求单独准备。

---

## 3. 环境要求

推荐使用独立 Python 环境。

当前项目本地开发环境：

| 项目 | 版本或配置 |
|---|---|
| 操作系统 | Windows |
| Python | 3.10.22 |
| PyTorch | 2.5.1+cu121 |
| TorchAudio | 2.5.1+cu121 |
| CUDA | 12.1 对应的 PyTorch 构建 |
| GPU | NVIDIA GPU |
| Gradio | 6.x |

上述为本地开发环境记录，其他系统和硬件环境需要重新验证。

---

## 4. 安装与配置

### 4.1 克隆仓库

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd VoiceGuard
```

请将命令中的地址替换为自己的 GitHub 仓库地址。

### 4.2 创建 Python 环境

```bash
conda create -n voiceguard python=3.10 -y
conda activate voiceguard
```

### 4.3 安装 PyTorch

如果使用支持 CUDA 12.1 的 NVIDIA GPU 环境：

```bash
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

如果没有 NVIDIA GPU，需要根据实际环境安装兼容的 CPU 版本。

### 4.4 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4.5 检查环境

```bash
python -c "import torch, gradio, soundfile, audioseal; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Gradio:', gradio.__version__)"
```

---

## 5. 模型权重准备

模型权重不直接存放在 GitHub 普通源码目录中，需要单独下载或配置。

### 5.1 Private kNN-VC

按照原始 Private kNN-VC 项目的 Release 和模型说明准备：

- WavLM 相关权重。
- HiFi-GAN 相关权重。
- Phone 和 Duration Predictor 相关权重。
- 四个目标说话人的特征文件。

四个目标说话人特征索引分别为 0、1、2、3。

原项目及实验资源：

https://github.com/carlosfranzreb/Private-kNN-VC

### 5.2 AudioSeal

安装 AudioSeal 依赖：

```bash
pip install audioseal soundfile
```

AudioSeal 使用 generator 和 detector 两组预训练权重。

Windows 本地缓存目录：

```text
C:\Users\<用户名>\.cache\audioseal\
```

对应缓存文件名：

```text
0f195d476dd87ca1bd7b09e6
94c8df0b1d5ea8e45af4c884
```

权重来源：

- Generator: https://hf-mirror.com/facebook/audioseal/resolve/main/generator_base.pth
- Detector: https://hf-mirror.com/facebook/audioseal/resolve/main/detector_base.pth

注意：缓存文件名是程序使用的哈希名称，不要直接将下载的原始文件名作为缓存文件名。

### 5.3 WMCodec

WMCodec 模型权重目录：

```text
WMCodec/
└── save_model/
    ├── config.json
    └── g_00150000
```

其中：

- `config.json`：模型配置。
- `g_00150000`：模型权重文件。

请按照 `WMCodec/WMCodec复现指南.md` 中的说明下载权重，并放置在对应目录。

---

## 6. 启动项目

在项目根目录执行：

```bash
conda activate voiceguard
python app_integrated.py
```

启动成功后，在浏览器访问：

```text
http://127.0.0.1:7861
```

项目提供三个主要功能页面：

1. 语音匿名化：Private kNN-VC。
2. 水印嵌入与检测：AudioSeal。
3. 编解码与水印验证：WMCodec。

首次使用模型时会加载对应模型及其权重。

---

## 7. API 接口

项目将三个模型封装为独立的 Python 接口：

| 模块 | API 类 | 主要功能 |
|---|---|---|
| Private kNN-VC | `PrivateKnnVC` | 文件级语音匿名化 |
| AudioSeal | `AudioSealAPI` | 水印嵌入与检测 |
| WMCodec | `WMCodecAPI` | 音频编解码、水印写入与提取 |

相关接口说明：

- `knnvc_api.py`
- `AudioSeal/AUDIOSEAL_API.md`
- `WMCodec/WMCodec_API.md`
- `API.md`

---

## 8. 输出结果

所有模型生成的音频文件默认保存至：

```text
outputs/
```

输出文件包括：

- 匿名化语音。
- AudioSeal 水印音频。
- WMCodec 编解码重建音频。

实际检测结果在 Web 页面对应模块中展示。

---

## 9. 项目说明与注意事项

1. 模型推理需要准备对应的预训练权重。
2. 使用 GPU 时，需要保证 NVIDIA 驱动、CUDA 对应的 PyTorch 构建及模型运行环境兼容。
3. WMCodec 输入音频在整合前端中会转换为 24 kHz 单声道 WAV，且时长必须大于 1.125 秒。
4. AudioSeal 的检测结果取决于输入音频及检测阈值。
5. 模型输出结果仅代表对应模型的处理与检测结果，不应将单次检测结果视为绝对真实性证明。
6. 请勿上传包含个人隐私的原始语音或模型权重到公开仓库。

---

## 10. 项目来源与参考

本项目整合并使用以下相关开源模型与研究：

- Private kNN-VC：语音匿名化。
- AudioSeal：音频水印嵌入与检测。
- WMCodec：端到端神经语音编解码与深度水印。

Private kNN-VC 原项目：

https://github.com/carlosfranzreb/Private-kNN-VC

SpAnE 框架：

https://github.com/carlosfranzreb/spane

AudioSeal：

https://github.com/facebookresearch/audioseal

---

## 11. 项目状态

VoiceGuard 当前已完成本地三模型接口整合与 Gradio 交互界面搭建。

后续工作：

- 完善项目部署配置。
- 完成华为云服务器环境配置。
- 实现云端运行与访问。
- 完成云端模型功能测试。
- 完善项目文档与演示材料。

---

**VoiceGuard — Speech Privacy Protection & Watermark Verification.**
