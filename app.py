
import gradio as gr
import torch
import uuid

from pathlib import Path
from knnvc_api import PrivateKnnVC


# ==================================================
# 1. 项目配置
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

model = None


# ==================================================
# 2. 模型初始化
# ==================================================

def get_model():

    global model

    if model is None:

        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"正在初始化模型，当前设备：{device}")

        model = PrivateKnnVC(
            device=device,
            dur_w=0.3,
            n_clusters=16
        )

        print("Private kNN-VC 初始化成功！")

    return model


# ==================================================
# 3. 音频匿名化
# ==================================================

def anonymize_audio(audio_path, target_idx, progress=gr.Progress()):

    if audio_path is None:
        raise gr.Error("请先上传原始语音文件。")

    if target_idx is None:
        raise gr.Error("请先选择目标说话人。")

    output_path = OUTPUT_DIR / (
        f"anonymized_{uuid.uuid4().hex}.wav"
    )

    try:

        progress(0.05, desc="正在准备模型...")

        vc_model = get_model()

        progress(0.35, desc="正在提取语音特征...")

        vc_model.anonymize_file(
            input_path=audio_path,
            output_path=output_path,
            target_idx=int(target_idx)
        )

        if not output_path.exists():
            raise RuntimeError("没有找到生成的匿名化音频。")

        progress(1.0, desc="语音匿名化完成！")

        status = (
            "处理成功！匿名化语音已经生成，"
            "现在可以试听或下载。"
        )

        return (
            str(output_path),
            str(output_path),
            status
        )

    except gr.Error:
        raise

    except Exception as e:

        if output_path.exists():
            output_path.unlink()

        print(f"模型处理错误：{e}")

        raise gr.Error(f"处理失败：{str(e)}")


# ==================================================
# 4. 页面 CSS
# ==================================================

CUSTOM_CSS = """

/* ===============================
   全局基础样式
================================ */

body {
    background: #F7F5F1 !important;
}

.gradio-container {
    max-width: 1160px !important;
    margin: auto !important;
    background: #F7F5F1 !important;
    color: #66564D !important;
    font-family: "Microsoft YaHei", "PingFang SC",
                 "Noto Sans SC", sans-serif !important;
}

#app-shell {
    gap: 22px;
    padding: 18px 22px 35px;
}

/* ===============================
   顶部导航
================================ */

#navbar {
    background: rgba(255,255,255,0.94);
    border: 1px solid #EBE4DC;
    border-radius: 15px;
    padding: 13px 22px;
}

#navbar a {
    text-decoration: none !important;
    color: #85766C !important;
    font-size: 13px;
    margin-left: 20px;
    transition: color 0.2s ease;
}

#navbar a:hover {
    color: #AD8279 !important;
}

.brand-name {
    color: #66564D;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.5px;
}

.brand-sub {
    color: #A09288;
    font-size: 9px;
    letter-spacing: 2px;
    margin-top: 2px;
}

/* ===============================
   首页介绍区域
================================ */

#hero {
    background: linear-gradient(
        115deg,
        #F2E9E3 0%,
        #F7F2EE 55%,
        #EAF0F2 100%
    );
    border: 1px solid #EAE1D9;
    border-radius: 20px;
    padding: 35px 38px;
    min-height: 185px;
    justify-content: center;
}

.hero-tag {
    color: #A27D73;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 600;
    margin-bottom: 13px;
}

.hero-title {
    color: #66564D;
    font-size: 34px;
    line-height: 1.5;
    font-weight: 650;
    letter-spacing: -1px;
}

.hero-highlight {
    color: #B58D84;
}

.hero-description {
    color: #8D7F75;
    font-size: 14px;
    line-height: 1.9;
    margin-top: 10px;
    max-width: 600px;
}

/* ===============================
   三步流程
================================ */

.step-card {
    background: #FFFFFF;
    border: 1px solid #EAE3DC;
    border-radius: 14px;
    padding: 15px 17px;
    min-height: 75px;
}

.step-number {
    color: #B9958C;
    font-size: 19px;
    font-weight: 650;
}

.step-name {
    color: #66564D;
    font-size: 14px;
    font-weight: 600;
    margin-top: 4px;
}

.step-desc {
    color: #A09288;
    font-size: 11px;
    margin-top: 4px;
}

/* ===============================
   工作台
================================ */

#workspace {
    background: #FFFFFF;
    border: 1px solid #E9E2DA;
    border-radius: 19px;
    padding: 24px;
    gap: 19px;
}

.workspace-title {
    color: #66564D;
    font-size: 21px;
    font-weight: 650;
}

.workspace-subtitle {
    color: #A09288;
    font-size: 12px;
    margin-top: 5px;
}

.audio-panel {
    background: #FAF9F7;
    border: 1px solid #EDE7E0;
    border-radius: 14px;
    padding: 17px;
    min-height: 250px;
}

.audio-heading {
    color: #66564D;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 12px;
}

.audio-note {
    color: #A09288;
    font-size: 11px;
    margin-top: 8px;
}

/* ===============================
   目标说话人
================================ */

#speaker-choice {
    gap: 12px;
}

#speaker-choice label {
    background: #FAF9F7 !important;
    border: 1px solid #EBE5DE !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    transition: all 0.2s ease;
}

#speaker-choice label:hover {
    background: #F5EFEB !important;
    border-color: #D8C1B9 !important;
}

#speaker-choice label:has(input:checked) {
    background: #F3E9E5 !important;
    border-color: #CDAFA6 !important;
    color: #765B52 !important;
}

#speaker-choice input[type="radio"] {
    accent-color: #B58D84 !important;
}

/* ===============================
   主操作按钮
================================ */

#run-btn button {
    background: #C5A098 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    min-height: 49px;
    font-size: 15px;
    font-weight: 600;
    box-shadow: none !important;
    transition: all 0.2s ease;
}

#run-btn button:hover {
    background: #AD837A !important;
    transform: translateY(-1px);
}

/* ===============================
   处理状态
================================ */

#status {
    color: #82968A;
    font-size: 13px;
    line-height: 1.8;
}

/* ===============================
   技术信息
================================ */

#tech-info {
    background: #F0F2F1;
    border: 1px solid #E5E9E5;
    border-radius: 13px;
    padding: 10px 16px;
}

#tech-info summary {
    color: #766E66;
    font-size: 13px;
    font-weight: 600;
}

#tech-info p {
    color: #94877D;
    font-size: 12px;
    line-height: 1.8;
}

/* ===============================
   页脚
================================ */

#footer {
    border-top: 1px solid #E9E2DA;
    padding: 22px 8px 5px;
    color: #A09288;
    font-size: 11px;
    line-height: 2;
}

#footer strong {
    color: #806D63;
    font-size: 15px;
}

footer {
    display: none !important;
}

/* ===============================
   响应式适配
================================ */

@media (max-width: 700px) {

    #app-shell {
        padding: 12px 10px 25px;
    }

    #hero {
        padding: 24px 20px;
    }

    .hero-title {
        font-size: 25px;
    }

    #workspace {
        padding: 15px;
    }

    #navbar {
        padding: 12px;
    }

    #navbar a {
        margin-left: 8px;
        font-size: 11px;
    }
}

"""


# ==================================================
# 5. Gradio 页面
# ==================================================

with gr.Blocks(
    title="VoiceGuard | 语音隐私保护"
) as demo:

    with gr.Column(elem_id="app-shell"):

        # ------------------------------------------
        # 顶部导航栏
        # ------------------------------------------

        gr.HTML(
            """
            <div id="navbar"
                 style="display:flex;
                        justify-content:space-between;
                        align-items:center;
                        flex-wrap:wrap;">

                <div>
                    <div class="brand-name">
                        VoiceGuard.
                    </div>

                    <div class="brand-sub">
                        VOICE PRIVACY PROTECTION
                    </div>
                </div>

                <nav>
                    <a href="#home">首页</a>
                    <a href="#workspace">语音处理</a>
                    <a href="#guide">使用指南</a>
                    <a href="#about">关于项目</a>
                </nav>

            </div>
            """
        )

        # ------------------------------------------
        # 首页介绍
        # ------------------------------------------

        with gr.Column(elem_id="hero"):

            gr.HTML(
                """
                <div id="home">

                    <div class="hero-tag">
                        VOICE PRIVACY PROTECTION
                    </div>

                    <div class="hero-title">
                        让声音自由表达，<br>
                        <span class="hero-highlight">
                            让隐私得到保护。
                        </span>
                    </div>

                    <div class="hero-description">
                        基于 Private kNN-VC 的语音匿名化系统。
                        通过简单的操作，实现语音身份转换，
                        为声音隐私增加一层保护。
                    </div>

                </div>
                """
            )

        # ------------------------------------------
        # 三步操作流程
        # ------------------------------------------

        with gr.Row():

            gr.HTML(
                """
                <div class="step-card" style="width:100%">
                    <div class="step-number">01</div>
                    <div class="step-name">上传语音</div>
                    <div class="step-desc">选择原始音频文件</div>
                </div>
                """
            )

            gr.HTML(
                """
                <div class="step-card" style="width:100%">
                    <div class="step-number">02</div>
                    <div class="step-name">选择声音</div>
                    <div class="step-desc">选择目标说话人</div>
                </div>
                """
            )

            gr.HTML(
                """
                <div class="step-card" style="width:100%">
                    <div class="step-number">03</div>
                    <div class="step-name">生成结果</div>
                    <div class="step-desc">试听并下载音频</div>
                </div>
                """
            )

        # ------------------------------------------
        # 核心工作台
        # ------------------------------------------

        with gr.Column(elem_id="workspace"):

            gr.HTML(
                """
                <div>
                    <div class="workspace-title">
                        语音匿名化工作台
                    </div>

                    <div class="workspace-subtitle">
                        上传你的语音，选择目标说话人，
                        开始生成匿名化音频。
                    </div>
                </div>
                """
            )

            # 音频区域

            with gr.Row(equal_height=True):

                with gr.Column(
                    scale=1,
                    elem_classes="audio-panel"
                ):

                    gr.HTML(
                        '<div class="audio-heading">'
                        '原始语音'
                        '</div>'
                    )

                    input_audio = gr.Audio(
                        label="上传音频文件",
                        sources=["upload"],
                        type="filepath"
                    )

                    gr.HTML(
                        '<div class="audio-note">'
                        '支持 WAV、M4A、MP3 等常见格式'
                        '</div>'
                    )

                with gr.Column(
                    scale=1,
                    elem_classes="audio-panel"
                ):

                    gr.HTML(
                        '<div class="audio-heading">'
                        '匿名化结果'
                        '</div>'
                    )

                    output_audio = gr.Audio(
                        label="处理后的语音",
                        type="filepath"
                    )

                    download_file = gr.File(
                        label="下载匿名化音频"
                    )

            # 目标说话人

            gr.Markdown(
                "### 选择目标说话人"
            )

            gr.Markdown(
                """
                <span style="color:#A09288;font-size:12px">
                选择希望转换成的目标声音。
                </span>
                """
            )

            target_speaker = gr.Radio(
                choices=[
                    ("目标说话人 0 · 女声", 0),
                    ("目标说话人 1 · 女声", 1),
                    ("目标说话人 2 · 男声", 2),
                    ("目标说话人 3 · 男声", 3)
                ],
                value=0,
                label="目标说话人",
                elem_id="speaker-choice"
            )

            # 开始处理

            run_button = gr.Button(
                "开始语音匿名化",
                variant="primary",
                elem_id="run-btn"
            )

            status = gr.Markdown(
                "等待上传音频...",
                elem_id="status"
            )

        # ------------------------------------------
        # 使用指南
        # ------------------------------------------

        with gr.Column(elem_id="guide"):

            gr.Markdown(
                """
                ## 使用指南

                **01 · 上传音频**

                选择需要匿名化的原始语音文件。

                **02 · 选择目标说话人**

                从四个预设目标说话人中选择一个。

                **03 · 开始处理**

                点击开始语音匿名化，等待模型完成推理。

                **04 · 试听与下载**

                在结果区域试听匿名化后的语音，
                并下载生成的 WAV 文件。
                """
            )

        # ------------------------------------------
        # 技术说明：默认折叠
        # ------------------------------------------

        with gr.Accordion(
            "技术信息 · 关于 Private kNN-VC",
            open=False,
            elem_id="tech-info"
        ):

            gr.Markdown(
                """
                本系统采用 Private kNN-VC 语音匿名化模型，
                通过目标说话人的语音特征实现输入语音的转换。

                | 项目 | 说明 |
                |---|---|
                | 模型 | Private kNN-VC |
                | 输入 | 用户上传的音频 |
                | 输出 | WAV 音频 |
                | 采样率 | 16000 Hz |
                | 声道 | 单声道 |
                | 目标说话人 | 4 个预设说话人 |
                """
            )

        # ------------------------------------------
        # 页脚
        # ------------------------------------------

        gr.HTML(
            """
            <div id="footer">

                <strong>VoiceGuard.</strong>

                <br>

                PRIVATE kNN-VC · SPEECH PRIVACY PROTECTION

                <br>

                语音匿名化系统 · 课程项目

                <br><br>

                Designed for Voice Privacy.
            </div>
            """
        )

    # ==========================================
    # 6. 按钮事件
    # ==========================================

    run_button.click(
        fn=anonymize_audio,
        inputs=[
            input_audio,
            target_speaker
        ],
        outputs=[
            output_audio,
            download_file,
            status
        ],
        concurrency_limit=1
    )


# ==================================================
# 7. 启动
# ==================================================

if __name__ == "__main__":

    demo.queue()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Soft(
            primary_hue="stone",
            secondary_hue="blue",
            neutral_hue="stone"
        ),
        css=CUSTOM_CSS
    )
