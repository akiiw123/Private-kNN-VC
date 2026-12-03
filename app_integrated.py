
import os
import sys
import gc
import uuid
import subprocess
from pathlib import Path

import gradio as gr
import torch
import soundfile as sf


# ============================================================
# 1. 项目路径与环境
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

AUDIOSEAL_DIR = ROOT / "AudioSeal"
WMCODEC_DIR = ROOT / "WMCodec"

os.chdir(ROOT)

sys.path.insert(0, str(WMCODEC_DIR))
sys.path.insert(0, str(AUDIOSEAL_DIR))

from knnvc_api import PrivateKnnVC
from audioseal_api import AudioSealAPI
from wmcodec_api import WMCodecAPI

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 55)
print("VoiceGuard 正在初始化")
print("设备:", DEVICE)
print("=" * 55)


# ============================================================
# 2. 模型管理
# ============================================================

models = {
    "knnvc": None,
    "audioseal": None,
    "wmcodec": None,
}


def release_models(keep):
    for name in models:
        if name != keep and models[name] is not None:
            models[name] = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_knnvc():
    if models["knnvc"] is None:
        release_models("knnvc")

        print("[VoiceGuard] 加载 Private kNN-VC...")

        models["knnvc"] = PrivateKnnVC(
            device=DEVICE,
            dur_w=0.3,
            n_clusters=16,
        )

    return models["knnvc"]


def get_audioseal():
    if models["audioseal"] is None:
        release_models("audioseal")

        print("[VoiceGuard] 加载 AudioSeal...")

        models["audioseal"] = AudioSealAPI(
            device=DEVICE
        )

    return models["audioseal"]


def get_wmcodec():
    if models["wmcodec"] is None:
        release_models("wmcodec")

        print("[VoiceGuard] 加载 WMCodec...")

        models["wmcodec"] = WMCodecAPI(
            device=DEVICE
        )

    return models["wmcodec"]


# ============================================================
# 3. 通用音频处理
# ============================================================

def convert_audio(input_path, sample_rate, output_name):

    if not input_path or not Path(input_path).is_file():
        raise ValueError("请先上传有效的音频文件")

    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        output_path = OUTPUT_DIR / output_name

        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-y",
                "-i", str(input_path),
                "-vn",
                "-ac", "1",
                "-ar", str(sample_rate),
                "-sample_fmt", "s16",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        return output_path

    except Exception as e:
        raise RuntimeError(f"音频转换失败：{e}")


def new_output(prefix):
    return OUTPUT_DIR / f"{prefix}_{uuid.uuid4().hex}.wav"


# ============================================================
# 4. Private kNN-VC
# ============================================================

def run_knnvc(audio_path, target_idx, progress=gr.Progress()):

    if audio_path is None:
        raise gr.Error("请上传原始音频")

    output_path = new_output("anonymized")

    try:
        progress(
            0.1,
            desc="正在加载 Private kNN-VC..."
        )

        model = get_knnvc()

        progress(
            0.3,
            desc="正在进行语音匿名化..."
        )

        model.anonymize_file(
            input_path=audio_path,
            output_path=output_path,
            target_idx=int(target_idx),
        )

        if not output_path.exists():
            raise RuntimeError("没有生成匿名化音频")

        progress(
            1,
            desc="处理完成"
        )

        return (
            str(output_path),
            str(output_path),
            "匿名化成功！可以试听或下载。",
        )

    except Exception as e:

        if output_path.exists():
            output_path.unlink()

        raise gr.Error(
            f"kNN-VC 处理失败：{e}"
        )


# ============================================================
# 5. AudioSeal 水印嵌入
# ============================================================

def run_audioseal_embed(audio_path, strength):

    if audio_path is None:
        raise gr.Error("请上传音频")

    output_path = new_output("audioseal")

    try:
        model = get_audioseal()

        model.embed_file(
            audio_path,
            output_path,
            strength=float(strength),
        )

        status = (
            "水印嵌入成功！\n\n"
            "处理状态：成功\n"
            f"水印强度：{float(strength):.1f}\n"
            f"输出文件：{output_path.name}\n\n"
            "注意：嵌入成功不等于检测验证成功。"
            "请使用下方的检测功能进行验证。"
        )

        return (
            str(output_path),
            str(output_path),
            status,
        )

    except Exception as e:

        if output_path.exists():
            output_path.unlink()

        raise gr.Error(
            f"AudioSeal 嵌入失败：{e}"
        )


# ============================================================
# 6. AudioSeal 水印检测
# ============================================================

def run_audioseal_detect(audio_path):

    if audio_path is None:
        raise gr.Error("请上传待检测音频")

    try:
        model = get_audioseal()

        result = model.detect_file(audio_path)

        probability = result["probability"]
        watermarked = result["is_watermarked"]
        bits = result["message_bits"]

        conclusion = (
            "检测结论：检测到水印"
            if watermarked
            else "检测结论：未检测到达到判定阈值的水印"
        )

        status = (
            "AudioSeal 水印检测报告\n"
            "━━━━━━━━━━━━━━━━━━━━\n\n"
            f"{conclusion}\n\n"
            f"水印概率：{probability:.4%}\n"
            f"检测阈值：50%\n"
            f"提取消息位：{bits}\n"
            f"判定状态：{'True' if watermarked else 'False'}\n\n"
            "检测完成。"
        )

        return status

    except Exception as e:

        raise gr.Error(
            f"AudioSeal 检测失败：{e}"
        )


# ============================================================
# 7. WMCodec 编解码与水印鲁棒性验证
# ============================================================

def run_wmcodec(
    audio_path,
    sign,
    attack_name,
    progress=gr.Progress(),
):

    if audio_path is None:
        raise gr.Error("请上传音频")

    converted = None
    output_path = new_output("wmcodec")

    try:

        progress(
            0.1,
            desc="正在转换为 24kHz 单声道 WAV..."
        )

        converted = convert_audio(
            audio_path,
            24000,
            f"wm_input_{uuid.uuid4().hex}.wav",
        )

        info = sf.info(str(converted))

        if info.duration <= 1.125:
            raise ValueError(
                f"音频必须超过 1.125 秒，当前只有 {info.duration:.3f} 秒"
            )

        progress(
            0.3,
            desc="正在加载 WMCodec..."
        )

        model = get_wmcodec()

        progress(
            0.5,
            desc="正在进行编解码与水印处理..."
        )

        result = model.run_file(
            converted,
            output_path,
            sign=sign.strip() if sign.strip() else None,
            attack_name=(
                attack_name
                if attack_name != "无攻击"
                else None
            ),
        )

        progress(
            1,
            desc="WMCodec 处理完成"
        )

        status = (
            "WMCodec 处理与水印验证报告\n"
            "━━━━━━━━━━━━━━━━━━━━\n\n"

            "一、处理信息\n"
            f"输出采样率：{result['sample_rate']} Hz\n"
            f"攻击类型：{result['attack'] or '无攻击'}\n\n"

            "二、水印信息\n"
            f"写入水印：{result['write_sign']}\n"
            f"提取水印：{result['extracted_sign']}\n\n"

            "三、验证结果\n"
            f"匹配位数：{result['matched_bits']}/4\n"
            f"水印准确率：{result['accuracy']:.2%}\n"
            f"Cross Entropy：{result['cross_entropy']:.8f}\n\n"

            "处理完成。"
        )

        return (
            str(output_path),
            str(output_path),
            status,
        )

    except Exception as e:

        if output_path.exists():
            output_path.unlink()

        raise gr.Error(
            f"WMCodec 处理失败：{e}"
        )

    finally:

        if converted and converted.exists():
            converted.unlink()


# ============================================================
# 8. 全局 UI 样式
# ============================================================

CSS = """

:root {
    --vg-bg: #F5F3EF;
    --vg-white: #FFFFFF;
    --vg-panel: #FCFBF9;
    --vg-text: #514942;
    --vg-muted: #92877E;
    --vg-border: #E9E3DC;
    --vg-accent: #A98276;
    --vg-accent-hover: #89685E;
    --vg-soft: #F1E9E3;
}

/* ===============================
   全局页面
================================ */

body {
    background: var(--vg-bg) !important;
    color: var(--vg-text) !important;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif !important;
}

.gradio-container {
    width: calc(100% - 64px) !important;
    max-width: 1280px !important;
    min-width: 0 !important;
    margin: 0 auto !important;
    padding: 24px 0 30px !important;
    background: var(--vg-bg) !important;
}

/* ===============================
   品牌栏
================================ */

#vg-brand {
    width: 100%;
    min-height: 76px;
    padding: 14px 26px;
    margin-bottom: 18px;

    background: white;
    border: 1px solid var(--vg-border);
    border-radius: 15px;

    display: flex;
    align-items: center;
}

.brand-name {
    font-size: 27px;
    font-weight: 750;
    color: var(--vg-text);
    letter-spacing: -0.7px;
}

.brand-dot {
    color: var(--vg-accent);
}

.brand-subtitle {
    font-size: 10px;
    letter-spacing: 2px;
    color: var(--vg-muted);
    margin-top: 3px;
}

/* ===============================
   首页介绍
================================ */

#vg-hero {
    width: 100%;
    min-height: 165px;
    padding: 30px 36px;
    margin-bottom: 20px;

    display: flex;
    justify-content: center;

    background: linear-gradient(
        115deg,
        #F0E7E1,
        #F8F4F0 55%,
        #EAF0F1
    );

    border: 1px solid #E8DED6;
    border-radius: 20px;
}

#vg-hero h1 {
    color: var(--vg-text);
    font-size: 29px;
    font-weight: 700;
}

#vg-hero p {
    color: #81766E;
    font-size: 15px;
    line-height: 1.8;
}

/* ===============================
   工作台
================================ */

#vg-workspace {
    width: 100%;
    min-width: 0;
    padding: 26px;

    background: white;
    border: 1px solid var(--vg-border);
    border-radius: 20px;

    box-shadow: 0 6px 24px rgba(70,55,45,.035);
}

#vg-workspace h2 {
    font-size: 23px;
    font-weight: 700;
    color: var(--vg-text);
}

/* ===============================
   Tab 导航
================================ */

#vg-workspace button[role="tab"] {
    min-height: 46px !important;
    padding: 10px 20px !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

#vg-workspace button[role="tab"][aria-selected="true"] {
    background: var(--vg-soft) !important;
    color: var(--vg-accent-hover) !important;
    border-color: #E8DAD1 !important;
}

#vg-workspace .tabitem {
    width: 100% !important;
    min-width: 0 !important;
    padding: 22px 2px 6px !important;
}

/* ===============================
   模块标题
================================ */

.vg-section-head {
    width: 100%;
    min-height: 88px;
    margin-bottom: 20px;
    padding: 4px 2px 15px;

    display: flex;
    flex-direction: column;
    justify-content: center;

    border-bottom: 1px solid var(--vg-border);
}

.vg-section-head h3 {
    font-size: 21px;
    font-weight: 700;
    color: var(--vg-text);
    margin: 0 0 7px;
}

.vg-section-head p {
    font-size: 13px;
    line-height: 1.7;
    color: var(--vg-muted);
    margin: 0;
}

/* ===============================
   左右双栏
================================ */

.vg-layout {
    width: 100% !important;
    display: flex !important;
    align-items: stretch !important;
    gap: 22px !important;
    flex-wrap: nowrap !important;
}

/* ===============================
   左右卡片
================================ */

.vg-panel {
    width: 100% !important;
    min-width: 0 !important;
    min-height: 650px !important;

    padding: 22px !important;

    background: var(--vg-panel) !important;
    border: 1px solid var(--vg-border) !important;
    border-radius: 17px !important;
}

.vg-panel h4 {
    margin: 0 0 12px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    color: var(--vg-text);
}

/* ===============================
   输入与输出音频区域
================================ */

.vg-audio-input {
    width: 100% !important;
    min-width: 0 !important;
    margin-bottom: 12px !important;
}

.vg-audio-output {
    width: 100% !important;
    min-width: 0 !important;
    margin-bottom: 12px !important;
}

/*
重要：
不对 Audio 组件内部的 button、svg、播放器图标
设置宽度、高度、字体大小或边距。
播放器使用 Gradio 自己的默认样式。
*/

/* ===============================
   自定义操作按钮
================================ */

/*
只作用于我们自己的 gr.Button。
不使用 .vg-panel button 这种宽泛选择器。
*/

.vg-action {
    width: 100% !important;
    margin-top: 10px !important;
}

.vg-action button {
    width: 100% !important;
    min-height: 46px !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

.vg-action.primary button {
    background: var(--vg-accent) !important;
    color: white !important;
    border-color: var(--vg-accent) !important;
}

.vg-action.primary button:hover {
    background: var(--vg-accent-hover) !important;
}

/* ===============================
   参数控件
================================ */

.vg-panel input,
.vg-panel textarea,
.vg-panel select {
    border-radius: 9px !important;
}

.vg-panel label {
    color: var(--vg-text);
}

/* ===============================
   结果报告区域
================================ */

.vg-report {
    width: 100% !important;
    margin-top: 14px !important;
}

.vg-report textarea {
    min-height: 210px !important;
    line-height: 1.8 !important;
    font-size: 13px !important;
    background: white !important;
    border: 1px solid var(--vg-border) !important;
    border-radius: 12px !important;
}

/* 报告标题 */

.vg-report-title {
    margin: 18px 0 8px;
    font-size: 15px;
    font-weight: 700;
    color: var(--vg-text);
}

/* 下载区域 */

.vg-download {
    width: 100% !important;
    margin-top: 12px !important;
}

/* ===============================
   结果说明
================================ */

.vg-hint {
    padding: 12px 14px;
    margin-top: 12px;
    border: 1px solid var(--vg-border);
    border-radius: 10px;
    background: white;
    color: var(--vg-muted);
    font-size: 12px;
    line-height: 1.8;
}

/* ===============================
   页脚
================================ */

#vg-footer {
    width: 100%;
    margin-top: 20px;
    padding: 24px 8px;

    text-align: center;
    color: var(--vg-muted);
    font-size: 12px;
    line-height: 1.9;

    border-top: 1px solid var(--vg-border);
}

#vg-footer b {
    font-size: 15px;
    color: var(--vg-text);
}

footer {
    display: none !important;
}

/* ===============================
   中等屏幕
================================ */

@media (max-width: 1050px) {

    .gradio-container {
        width: calc(100% - 40px) !important;
    }

    #vg-workspace {
        padding: 20px;
    }

    .vg-panel {
        padding: 18px !important;
    }
}

/* ===============================
   窄屏
================================ */

@media (max-width: 760px) {

    .gradio-container {
        width: calc(100% - 24px) !important;
        padding: 12px 0 20px !important;
    }

    #vg-brand {
        min-height: 65px;
        padding: 12px 16px;
    }

    .brand-name {
        font-size: 22px;
    }

    .brand-subtitle {
        font-size: 8px;
        letter-spacing: 1px;
    }

    #vg-hero {
        min-height: 140px;
        padding: 22px;
    }

    #vg-hero h1 {
        font-size: 23px;
    }

    #vg-workspace {
        padding: 14px;
    }

    #vg-workspace .tabitem {
        padding: 16px 0 4px !important;
    }

    .vg-layout {
        flex-direction: column !important;
        flex-wrap: wrap !important;
    }

    .vg-panel {
        min-height: 0 !important;
        padding: 16px !important;
    }

    .vg-report textarea {
        min-height: 180px !important;
    }
}
"""


# ============================================================
# 9. 页面组件
# ============================================================

with gr.Blocks(
    title="VoiceGuard | 语音隐私保护",
) as demo:

    # -------------------------------
    # 品牌栏
    # -------------------------------

    gr.HTML("""
    <div id="vg-brand">
        <div>
            <div class="brand-name">
                VoiceGuard<span class="brand-dot">.</span>
            </div>
            <div class="brand-subtitle">
                VOICE PRIVACY &amp; AUTHENTICITY PLATFORM
            </div>
        </div>
    </div>
    """)

    # -------------------------------
    # 首页介绍
    # -------------------------------

    with gr.Column(elem_id="vg-hero"):

        gr.Markdown("""
        # 让声音自由表达，让隐私得到保护。

        基于 Private kNN-VC、AudioSeal 和 WMCodec 的语音隐私保护与真实性验证平台。
        """)

    # -------------------------------
    # 工作台
    # -------------------------------

    with gr.Column(elem_id="vg-workspace"):

        gr.Markdown("## 模型工作台")

        gr.Markdown(
            "选择功能模块，上传音频并完成处理。"
        )

        with gr.Tabs():

            # ==================================================
            # TAB 1：Private kNN-VC
            # ==================================================

            with gr.Tab("01 · 语音匿名化"):

                gr.HTML("""
                <div class="vg-section-head">
                    <h3>Private kNN-VC</h3>
                    <p>
                        将输入语音转换为目标说话人的音色，
                        以降低原始说话人身份暴露风险。
                    </p>
                </div>
                """)

                with gr.Row(
                    equal_height=True,
                    elem_classes=["vg-layout"],
                ):

                    # 左侧输入

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 01 · 输入与参数")

                        knn_input = gr.Audio(
                            label="原始音频",
                            type="filepath",
                            sources=["upload"],
                            elem_classes=["vg-audio-input"],
                        )

                        speaker = gr.Radio(
                            choices=[
                                ("目标说话人 0 · 女声", 0),
                                ("目标说话人 1 · 女声", 1),
                                ("目标说话人 2 · 男声", 2),
                                ("目标说话人 3 · 男声", 3),
                            ],
                            value=0,
                            label="选择目标说话人",
                        )

                        with gr.Column(
                            elem_classes=["vg-action", "primary"]
                        ):
                            knn_button = gr.Button(
                                "开始语音匿名化",
                                variant="primary",
                            )

                    # 右侧结果

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 02 · 匿名化结果")

                        knn_output = gr.Audio(
                            label="匿名化音频",
                            type="filepath",
                            elem_classes=["vg-audio-output"],
                        )

                        gr.HTML(
                            '<div class="vg-report-title">处理状态</div>'
                        )

                        knn_status = gr.Textbox(
                            label="",
                            value="等待处理...",
                            lines=4,
                            interactive=False,
                            elem_classes=["vg-report"],
                        )

                        knn_download = gr.File(
                            label="下载匿名化音频",
                            elem_classes=["vg-download"],
                        )

                knn_button.click(
                    run_knnvc,
                    inputs=[
                        knn_input,
                        speaker,
                    ],
                    outputs=[
                        knn_output,
                        knn_download,
                        knn_status,
                    ],
                )

            # ==================================================
            # TAB 2：AudioSeal
            # ==================================================

            with gr.Tab("02 · AudioSeal 水印"):

                gr.HTML("""
                <div class="vg-section-head">
                    <h3>AudioSeal · 水印嵌入与检测</h3>
                    <p>
                        为音频嵌入不可感知水印，
                        并检测音频中是否包含水印信息。
                    </p>
                </div>
                """)

                with gr.Row(
                    equal_height=True,
                    elem_classes=["vg-layout"],
                ):

                    # 左侧输入

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 01 · 输入与操作")

                        seal_input = gr.Audio(
                            label="上传待处理音频",
                            type="filepath",
                            sources=["upload"],
                            elem_classes=["vg-audio-input"],
                        )

                        strength = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=1.0,
                            step=0.1,
                            label="水印强度",
                        )

                        with gr.Column(
                            elem_classes=["vg-action", "primary"]
                        ):
                            embed_button = gr.Button(
                                "嵌入水印",
                                variant="primary",
                            )

                        with gr.Column(
                            elem_classes=["vg-action"]
                        ):
                            detect_button = gr.Button(
                                "检测当前上传音频",
                                variant="secondary",
                            )

                        gr.HTML("""
                        <div class="vg-hint">
                            <b>操作说明</b><br>
                            嵌入水印：生成包含水印的音频文件。<br>
                            检测水印：检测当前上传的原始音频。
                        </div>
                        """)

                    # 右侧输出和检测报告

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 02 · 音频与检测报告")

                        seal_output = gr.Audio(
                            label="水印嵌入后的音频",
                            type="filepath",
                            elem_classes=["vg-audio-output"],
                        )

                        seal_download = gr.File(
                            label="下载带水印音频",
                            elem_classes=["vg-download"],
                        )

                        gr.HTML(
                            '<div class="vg-report-title">水印处理与检测结果</div>'
                        )

                        seal_status = gr.Textbox(
                            label="",
                            value="等待水印处理或检测...",
                            lines=9,
                            interactive=False,
                            elem_classes=["vg-report"],
                        )

                # 嵌入回调：输出音频、文件、处理报告

                embed_button.click(
                    run_audioseal_embed,
                    inputs=[
                        seal_input,
                        strength,
                    ],
                    outputs=[
                        seal_output,
                        seal_download,
                        seal_status,
                    ],
                )

                # 检测回调：输出检测报告

                detect_button.click(
                    run_audioseal_detect,
                    inputs=[
                        seal_input,
                    ],
                    outputs=[
                        seal_status,
                    ],
                )

            # ==================================================
            # TAB 3：WMCodec
            # ==================================================

            with gr.Tab("03 · WMCodec 编解码"):

                gr.HTML("""
                <div class="vg-section-head">
                    <h3>WMCodec · 编解码与水印鲁棒性验证</h3>
                    <p>
                        对音频进行神经编解码重建，
                        并验证水印在不同攻击条件下的提取情况。
                    </p>
                </div>
                """)

                with gr.Row(
                    equal_height=True,
                    elem_classes=["vg-layout"],
                ):

                    # 左侧输入和参数

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 01 · 输入与处理设置")

                        wm_input = gr.Audio(
                            label="上传待处理音频",
                            type="filepath",
                            sources=["upload"],
                            elem_classes=["vg-audio-input"],
                        )

                        sign_input = gr.Textbox(
                            label="写入水印",
                            value="a3f1",
                            placeholder="输入4位十六进制水印，例如 a3f1",
                        )

                        attack = gr.Dropdown(
                            choices=[
                                "无攻击",
                                "CLP",
                                "RSP-90",
                                "Noise-W35",
                                "SS-01",
                                "AS-90",
                                "EA-0301",
                                "LP5000",
                            ],
                            value="无攻击",
                            label="攻击类型",
                        )

                        with gr.Column(
                            elem_classes=["vg-action", "primary"]
                        ):
                            wm_button = gr.Button(
                                "开始编解码与水印验证",
                                variant="primary",
                            )

                        gr.HTML("""
                        <div class="vg-hint">
                            <b>处理说明</b><br>
                            输入音频将转换为 24kHz 单声道 WAV。<br>
                            音频长度必须大于 1.125 秒。
                        </div>
                        """)

                    # 右侧输出与报告

                    with gr.Column(
                        scale=1,
                        elem_classes=["vg-panel"],
                    ):

                        gr.Markdown("#### 02 · 重建音频与验证结果")

                        wm_output = gr.Audio(
                            label="编解码重建音频",
                            type="filepath",
                            elem_classes=["vg-audio-output"],
                        )

                        wm_download = gr.File(
                            label="下载重建音频",
                            elem_classes=["vg-download"],
                        )

                        gr.HTML(
                            '<div class="vg-report-title">水印验证报告</div>'
                        )

                        wm_status = gr.Textbox(
                            label="",
                            value="等待 WMCodec 处理...",
                            lines=11,
                            interactive=False,
                            elem_classes=["vg-report"],
                        )

                wm_button.click(
                    run_wmcodec,
                    inputs=[
                        wm_input,
                        sign_input,
                        attack,
                    ],
                    outputs=[
                        wm_output,
                        wm_download,
                        wm_status,
                    ],
                )

    # ==================================================
    # 页脚
    # ==================================================

    gr.HTML("""
    <div id="vg-footer">
        <b>VoiceGuard.</b><br>
        PRIVATE kNN-VC · AUDIOSEAL · WMCODEC<br>
        Speech Privacy Protection
    </div>
    """)


# ============================================================
# 10. 启动程序
# ============================================================

if __name__ == "__main__":

    demo.queue(default_concurrency_limit=1)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True,

        theme=gr.themes.Soft(
            primary_hue="stone",
            secondary_hue="blue",
            neutral_hue="stone",
        ),

        css=CSS,
    )
