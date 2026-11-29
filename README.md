# VoiceGuard · Private kNN-VC

VoiceGuard 是基于 Private kNN-VC 的本地语音匿名化演示。可以在 Gradio 页面上传语音、选择预设目标说话人并试听或下载结果，也可以通过 [Python API](API.md) 处理单个音频文件。

## 安装

以下命令以 Windows PowerShell 和 Python 3.10 为例。从仓库根目录运行。

```powershell
py -3.10 -m venv .venv
```

先安装同版本的 PyTorch 和 TorchAudio。根据设备选择其中一条命令。

```powershell
# NVIDIA GPU（CUDA 12.1）
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# CPU
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

其他平台或 CUDA 构建见 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)。

## 准备模型文件

从可信来源取得权重和目标说话人特征。上游发布资源见 [Private kNN-VC Releases](https://github.com/carlosfranzreb/private_knnvc/releases)。将文件按以下相对路径放置。

```text
checkpoints/
  WavLM-Large.pt
  phone_decoder.pt
  duration_decoder.pt
  knnvc/
    hifigan.pt
    hifigan.json
target_feats/
  0.pt
  1.pt
  2.pt
  3.pt
```

`target_feats/` 仅放按索引连续命名的特征文件。上游四个索引对应的 LibriTTS 说话人依次为 7585、6967、6077 和 517。权重、特征、测试音频和生成文件均存放在本地。

## 运行页面

```powershell
.\.venv\Scripts\python.exe app.py
```

打开 [本地页面](http://127.0.0.1:7860)。上传音频，选择目标说话人，再点击开始语音匿名化。程序在首次处理时加载模型，有可用 CUDA 时选择 GPU，否则选择 CPU。结果保存在 `outputs/`，格式为 16 kHz 单声道 WAV。

使用 Python 调用时参见 [API.md](API.md)。`test_api.py` 是手动推理脚本，按当前代码需要 CUDA 和 `experiment_results/Chinese/Chinese-original.wav`，并写入 `experiment_results/api_test_0.wav` 到 `api_test_3.wav`。这些输出路径必须尚未被占用。

## 上游研究资源

可另行安装 JupyterLab 以运行 `demo.ipynb` 和 `create_samples.ipynb`。Notebook 中的设备与音频路径需按本机环境调整。可试听 [上游演示样本](https://carlosfranzreb.github.io/2025/05/23/private-knnvc.html)。许可证见 [LICENSE.txt](LICENSE.txt)。


## How to reproduce our experiments

We have summarized the most important results in the CSV file called "vpc_results.csv".

The model is implemented to work with the [SpAnE framework](https://github.com/carlosfranzreb/spane). All datasets required by the VPC evaluation are anonymized with SpAnE. Then, the datafiles for the VPC 2024 evaluation are created and the evaluation is run.

### 1. Install SpAnE

Open a terminal and change directory to the location where you want to install the software.

```bash
git clone https://github.com/carlosfranzreb/spkanon_eval
cd spkanon_eval
bash ./build/framework.sh
```

### 2. Add the model

Now, to add the code of private kNN-VC to SpAnE, place the folder `private_knnvc` there. It should be placed at the root directory of SpAnE for all the paths set in the config to work.

### 3. Download the model checkpoints

The model checkpoints are all zipped together in the released `checkpoints.zip` file. Unzip them at the same level as `private_knnvc`. The structure should be like follows:

```bash
spkanon_eval/       # root directory
    spkanon_eval/   # this is the source code of the framework
    private_knnvc/  # this is the model code
    checkpoints/    # here are the model checkpoints
```

### 4. Run the inference

The configuration file to run the inference is called `vpc2024/spane_cfg.yaml`. There you will find comments explaining the most relevant parameters.

#### Datasets

One parameter which you will definitely need to change is `data.config.root_folder`, where you have to write the location of the directory that contains all the datasets. To run the VPC24 evaluation, you will need:

1. Their LibriSpeech test and dev sets, which they have converted from FLAC to WAV. See the [VPC repository](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024).
2. the original LibriSpeech train-clean-360, which you can download from [OpenSLR](https://www.openslr.org/12).
3. The IEMOCAP datasets, for which you have to [request access from USC](https://sail.usc.edu/iemocap/iemocap_release.htm).

For the target speakers, we use a subset from LibriTTS train-other-500. You can download it from [OpenSLR](https://openslr.org/60/).

Then you can run the inference where all data is anonymized with the following command from the root, where the configuration file is expected to be:

```bash
python spkanon_eval/run.py --config ./vpc2024/spane_cfg.yaml
```

### 5. Run the VPC evaluation

To run the VPC evaluation, you have to install it following their instructions, which you can find in their [GitHub repository](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024). You should install it beside SpAnE.

Then, you need to create the necessary datafiles with the Python script `vpc2024/create_datafiles_vpc.py`, in this repository. Set its SPKANON_DIR and VPC_DIR to the local installations and supply the create_dirs.sh helper expected at SPKANON_DIR/vpc2024/create_dirs.sh. That helper is absent from this repository. The script takes two arguments:

1. `suffix`: how the experiment is called. The VPC folders with the anonymized data will be appended this suffix, e.g. "iemocap_experiment1".
2. `data_dir`: the directory where the anonymized data is found. Check the parameter `log_dir` from the SpAnE inference configuration.

Run `python vpc2024/create_datafiles_vpc.py SUFFIX DATA_DIR` from the project root after those prerequisites are in place. Once the datafiles have been created, you can run the VPC evaluation with the following bash script:

```bash
SUFFIX=your_suffix_here
cd /path/to/Voice-Privacy-Challenge-2024
pip install -r ./requirements.txt
apt update && apt install -y zip
python run_evaluation.py --config configs/eval_pre.yaml --overwrite "{\"anon_data_suffix\": \"_$SUFFIX\"}" --force_compute True
python run_evaluation.py --config configs/eval_post.yaml --overwrite "{\"anon_data_suffix\": \"_$SUFFIX\"}" --force_compute True
results_summary_path_orig=exp/results_summary/eval_orig${SUFFIX}/results_orig.txt # the same value as $results_summary_path in configs/eval_pre.yaml
results_summary_path_anon=exp/results_summary/eval_anon${SUFFIX}/results_anon.txt # the same value as $results_summary_path in configs/eval_post.yaml
results_exp=exp/results_summary
{ cat "${results_summary_path_orig}"; echo; cat "${results_summary_path_anon}"; } > "${results_exp}/result_for_rank${SUFFIX}"
zip ${results_exp}/result_for_submission${SUFFIX}.zip -r exp/asr/*${SUFFIX} exp/asr/*${SUFFIX}.csv exp/ser/*${SUFFIX}.csv exp/results_summary/*${SUFFIX}* exp/asv_orig/*${SUFFIX} exp/asv_orig/*${SUFFIX}.csv exp/asv_anon${SUFFIX}
```
