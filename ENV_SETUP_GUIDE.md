# NPC 环境搭建与最小运行指南

代码根目录是包含 `README.md`、`train_classifier.py`、`main_prior.py` 和 `main_npc.py` 的内层 `NPC-main`。
测试使用本机已有的 CIFAR-10。脚本校验 CIFAR-10 原始批次，从训练集和测试集中分别按类抽取 400 和 100 张图，按官方流程归一化并生成名义比例为 20% 的对称标签噪声。种子为 0，原始 `DATASETS` 仅读取。产物写入指定的新目录。

## 软件版本

| 组件 | 版本 |
| --- | --- |
| Python / pip | 3.8.20 / 24.3.1 |
| PyTorch / torchvision | 1.9.0 / 0.10.0 |
| GPU wheel 的 CUDA 运行时 | 11.1（`+cu111`） |
| CPU wheel | 同核心版本，构建后缀 `+cpu` |
| NumPy / SciPy / scikit-learn | 1.19.5 / 1.7.3 / 1.0.2 |
| matplotlib / Pillow / tqdm | 3.5.1 / 9.5.0 / 4.62.3 |

核心版本沿用上游 `requirements.txt`。源代码调用 scikit-learn，无需额外安装 `sklearn` 占位包。源码无 pandas、seaborn 或 torchaudio 引用，本流程省去这些包。Pillow 固定为兼容 Python 3.8 的版本。

## Windows x86-64 手动安装

使用已初始化 Conda 的 PowerShell。若当前 PowerShell 无法执行 `conda activate`，先从 Anaconda Prompt 执行 `conda init powershell`，再重开 PowerShell。

```powershell
Set-Location -LiteralPath 'I:\桌面\Codex_Project\NoiseFM\NPC-main\NPC-main'
conda create --override-channels -c https://conda.anaconda.org/conda-forge -n npc-repro python=3.8.20 pip=24.3.1 -y
conda activate npc-repro
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip install --only-binary=:all: 'torch==1.9.0+cu111' 'torchvision==0.10.0+cu111' --find-links https://download.pytorch.org/whl/torch_stable.html
```

GPU 环境也可以在空环境名上从项目根目录运行 `conda env create -f environment.yml`，然后 `conda activate npc-repro`。
只有 CPU 可用时，采用相同的 Conda 和 `requirements.txt` 步骤，PyTorch 安装命令如下。

```powershell
python -m pip install --only-binary=:all: 'torch==1.9.0+cpu' 'torchvision==0.10.0+cpu' --find-links https://download.pytorch.org/whl/torch_stable.html
```

Windows 的旧 CUDA wheel 约 3.13 GB。如果下载中断，可从官方链接把完整 wheel 缓存到本地，并把两个 `torch==...` 和 `torchvision==...` 参数换成对应本机 `.whl` 文件路径。Conda 配置和安装输出见 `repro/setup-logs/`。

## Linux x86-64 远程服务器

先在 SSH 登录后确认架构和 glibc，以及 GPU 节点实际可见的设备。Python 的 Conda 构建要求 glibc 2.17 或以上。

```bash
uname -m
getconf GNU_LIBC_VERSION
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
```

在已有 Conda 的 Bash 中执行。必要时先运行 `source "$(conda info --base)/etc/profile.d/conda.sh"`。把这份 NPC 源码目录和现有 CIFAR-10 批次放到服务器的实际工作路径。

```bash
cd /path/to/NPC-main
conda create --override-channels -c https://conda.anaconda.org/conda-forge -n npc-repro python=3.8.20 pip=24.3.1 -y
conda activate npc-repro
python -m pip install --only-binary=:all: -r requirements.txt
```

选用以下一条 PyTorch 安装命令。两种构建都保留相同的核心版本。

```bash
# NVIDIA 驱动和 GPU 与旧版 CUDA 11.1 wheel 兼容
python -m pip install --only-binary=:all: 'torch==1.9.0+cu111' 'torchvision==0.10.0+cu111' --find-links https://download.pytorch.org/whl/torch_stable.html

# 无 GPU、GPU 未分配或旧 wheel 无法在该 GPU 上执行时使用 CPU
python -m pip install --only-binary=:all: 'torch==1.9.0+cpu' 'torchvision==0.10.0+cpu' --find-links https://download.pytorch.org/whl/torch_stable.html
```

NVIDIA 的 CUDA 11.1 GA 配套驱动参考值为 Linux 455.23、Windows 456.38。使用更新的 NVIDIA 驱动时，仍需用下节的 CUDA 张量测试验证 GPU 能执行这个旧构建。`nvidia-smi` 页首的 CUDA 版本表示驱动支持的 CUDA 上限，`torch.version.cuda` 显示当前 PyTorch wheel 的构建版本。wheel 带有本流程所需的 CUDA 用户态库，运行这些脚本只要求兼容驱动；无需为此安装同版本系统 CUDA Toolkit。Linux 安装会由 pip 选择 Linux wheel，`environment.yml` 也采用平台无关的顶层约束。

参考 [PyTorch 历史版本安装说明](https://docs.pytorch.org/get-started/previous-versions/#v190) 和 [NVIDIA CUDA 11.1 发布说明](https://docs.nvidia.com/cuda/archive/11.1.0/cuda-toolkit-release-notes/index.html)。

## 验证环境

以下命令在 Windows 和 Linux 均可执行。

```text
python --version
python -m pip --version
python -m pip check
python -c "import torch, torchvision, numpy, scipy, sklearn, matplotlib; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'CUDA build', torch.version.cuda, 'CUDA available', torch.cuda.is_available()); print(numpy.__version__, scipy.__version__, sklearn.__version__, matplotlib.__version__)"
```

GPU 环境再执行实际的 CUDA 卷积。CPU 环境应显示 `CUDA build None` 和 `CUDA available False`。

```text
python -c "import torch; assert torch.cuda.is_available(); x=torch.ones(1,1,5,5,device='cuda'); y=torch.nn.functional.conv2d(x,torch.ones(1,1,3,3,device='cuda')); torch.cuda.synchronize(); assert y.sum().item()==81; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list(), 'cuDNN', torch.backends.cudnn.version())"
```

## 从本地原始数据生成一份噪声数据

在已激活 `npc-repro` 的代码根目录执行以下命令。以本地已有的 `../DATASETS/cifar-10-batches-py/` 为例。

```bash
python prepare_data.py --dataset CIFAR10 --data_dir ../DATASETS/ --noise_type sym --noisy_ratio 0.2
```

输出 `../DATASETS/CIFAR10_20.0_sym.pk`。脚本以固定的数据种子 0 生成标签，每次只处理指定的数据集和噪声设置，已有同名文件时直接复用。三条训练入口继续使用 `--data_dir ../DATASETS/ --dataset CIFAR10 --noise_type sym --noisy_ratio 0.2`。

支持原始 CIFAR-10、MNIST 和 Fashion-MNIST（`FMNIST`），以及 `sym`、`asym`、`clean`。数据需预先按 torchvision 目录结构放置，脚本全程离线。干净数据使用 `--noise_type clean`，并省略比例或传 `--noisy_ratio 0`。实例依赖噪声 `idn`、`idnx` 需按上游对应流程分别准备。

如需将 `.pk` 写到单独的缓存目录，给准备命令传 `--output_dir /path/to/cache`，并将三个训练入口的 `--data_dir` 同时改成 `/path/to/cache/`。

## 从激活环境到运行四阶段

Windows PowerShell（GPU）。把 `--gpu 0` 改为 `--gpu -1` 可走 CPU。`--run-dir` 必须是新目录。

```powershell
conda activate npc-repro
Set-Location -LiteralPath 'I:\桌面\Codex_Project\NoiseFM\NPC-main\NPC-main'
python -u repro/smoke.py --dataset-root 'I:\桌面\Codex_Project\NoiseFM\DATASETS' --run-dir repro/runs/cifar10-manual --gpu 0 2>&1 | Tee-Object -FilePath cifar10-manual.log
```

Linux Bash。`--dataset-root` 指向直接包含 `cifar-10-batches-py` 的目录。脚本使用 `--gpu` 设置 CUDA 设备，调度器分配 GPU 时使用获配的设备编号；若只有 CPU 构建，传 `--gpu -1`。

```bash
conda activate npc-repro
cd /path/to/NPC-main
set -o pipefail
python -u repro/smoke.py --dataset-root /path/to/DATASETS --run-dir repro/runs/cifar10-linux --gpu 0 2>&1 | tee cifar10-linux.log
```

脚本准备 `data/CIFAR10_20.0_sym.pk`。三个入口使用仓库内的包导入，从仓库根目录运行即可。测试将 DataLoader worker 数设为 0，并限制 CPU 线程，避免 Windows 为小数据反复启动多个 worker。正式运行可沿用默认 epoch 和下文的 worker 配置。脚本在运行目录按顺序执行如下命令；`<NPC_ROOT>` 是代码根目录，`<GPU>` 是传入的 GPU 编号或 `-1`。

```text
python -u <NPC_ROOT>/train_classifier.py --dataset CIFAR10 --noise_type sym --noisy_ratio 0.2 --class_method no_stop --seed 0 --data_dir data/ --classifier_epochs 1 --batch_size 32 --set_gpu <GPU>
python -u <NPC_ROOT>/main_prior.py --dataset CIFAR10 --noise_type sym --noisy_ratio 0.2 --class_method no_stop --seed 0 --data_dir data/ --classifier_epochs 1 --batch_size 32 --set_gpu <GPU>
python -u <NPC_ROOT>/main_npc.py --dataset CIFAR10 --noise_type sym --noisy_ratio 0.2 --class_method no_stop --seed 0 --data_dir data/ --classifier_epochs 1 --batch_size 32 --set_gpu <GPU> --post_method npc --knn_mode onehot --prior_norm 5 --total_iter 1 --predictions_path test_predictions.npz
```

`--data_dir` 的末尾 `/` 供官方数据加载器拼接文件名。三个入口的 `--classifier_epochs` 必须一致，检查点目录名含该值。官方 `main_npc.py` 在保存 CVAE 权重后重新载入分类器和 CVAE，并在同一进程执行测试校正。

## 可选分类器骨干

分类器（`train_classifier.py` 或 `train_classifier_best.py`）、`main_prior.py` 和 `main_npc.py` 都支持 `--backbone resnet18`、`--backbone resnet34` 和 `--backbone resnet50`。同一次实验的三个阶段传相同的 `--backbone`。骨干名会进入检查点、KNN 和 NPC 的产物路径。省略参数时沿用各数据集原有的模型和路径。

显式选择的 ResNet 从随机权重开始。对 CIFAR-10 使用 3×3、步长 1 的输入卷积，并去掉 stem 最大池化，直接读取原始分辨率的数据。分类头使用原配置的 dropout 概率。ResNet-18 和 ResNet-34 的 KNN 特征为 512 维，ResNet-50 为 2048 维，CVAE 从所选分类器复制骨干权重，并保持原有损失和训练轮数配置。CausalNL 的 VAE 继续使用原有数据集骨干。

## 训练进度与 Linux DataLoader

直接在交互终端运行三个训练入口时，tqdm 显示分类器训练、验证、测试、预测保存、KNN 特征提取、CVAE 训练和校正测试的批次进度。每次数据遍历结束后会清除进度条，原有的 epoch、损失和准确率继续按行输出。KNN 的单次 scikit-learn 调用期间显示阶段文字。

进度条默认只在标准错误连接终端时显示。`2>&1 | tee` 等合并重定向和冒烟脚本的阶段日志默认使用普通文本。可在命令前设置 `NPC_PROGRESS=0` 关闭进度条，或设 `NPC_PROGRESS=1` 强制显示。

Linux 默认 `NPC_NUM_WORKERS=0`，由主进程加载数据，避免 PyTorch 1.9 在 `fork` 子进程中重复重建 Caffe2 CPU 线程池。显式设置正数时，Linux 使用 `spawn` 启动独立 worker。全量 CIFAR-10 的数据集会传给每个 worker，启用前需考虑额外内存和启动开销。GPU 仍由各入口的 `--set_gpu` 独立指定。

## 产物和检查

| 文件或目录（相对于运行目录） | 内容 |
| --- | --- |
| `01-classifier.log`、`02-knn-prior.log`、`03-04-cvae-and-test.log` | 官方入口的实际命令、标准输出、标准错误和退出码 |
| `subset_indices.npz`、`data/CIFAR10_20.0_sym.pk` | 抽样索引和 NPC 格式数据副本 |
| `classifier_model/result_model/` 下的 `*classifier.pk` | 基础分类器权重 |
| `classifier_model/result/` 下的 `CIFAR10_20.0_sym.pk`、`onehot_*.pk`、`proba_*.pk` | 分类器训练/验证标签与两种 KNN prior |
| `result_model/` 下的 `*_AE.pk` | CVAE 权重 |
| `result/` 下的 `Configs.txt` 和 `*.csv` | 测试准确率、CVAE 损失和实际配置 |
| `test_predictions.npz` | 测试索引、真实标签、基线与校正后概率矩阵和标签 |

脚本核对训练与测试样本数、两份检查点的所有张量、7 个训练指标文件，以及 KNN 和测试概率的维度、有限值和行归一化。测试标签与输入样本顺序对齐，逐样本概率的 `argmax` 与输出标签一致，逐样本准确率与官方配置报告一致。

上游 CIFAR-10 CNN 在前向中调用 `F.dropout2d` 时省略了 `training` 参数，因此 `eval()` 下仍会采样。分类器训练末尾记录的测试准确率与最终评估导出的基线准确率可能不同，比较基线和校正时使用同一个 `test_predictions.npz` 中的结果。这里保留上游前向逻辑。

## 本地代码改动

- `train_classifier.py`、`main_prior.py`、`main_npc.py` 增加可选的分类器 epoch 和 batch size 参数，以相同目录命名贯穿三个入口。
- `library/util/dataloader.py` 支持 `NPC_NUM_WORKERS`。Linux 默认 0，其他平台默认 8。
- `main_npc.py`、`evaluate.py` 增加逐样本 `.npz` 导出，沿用官方计算出的校正概率与标签。
- `repro/smoke.py` 封装离线子集准备、官方命令及产物检查。模型、损失函数、优化器和标签校正公式均使用官方实现。

实际操作及测试命令见 `repro/COMMANDS.md`。

## 本机实测结果（2026-11-27）

Windows 的 `npc-repro` 位于 `I:\anaconda3\envs\npc-repro`。RTX 3050（计算能力 8.6，驱动 621.01）通过 CUDA 11.1 实际卷积测试，PyTorch 报告 cuDNN 8.0.5。

| 阶段 | CUDA 11.1 运行结果 |
| --- | --- |
| 基础分类器 | 1 epoch，训练损失 2.33442，权重含 65 个有限张量 |
| KNN Prior | 400 个 onehot 类别及 400×10 概率矩阵，全部通过检查 |
| CVAE | 1 epoch，总损失 11.67564，权重含 69 个有限张量 |
| 测试预测与校正 | 100×10 概率矩阵，基线 18%、校正后 13%，62 个标签改变 |

主结果见 `repro/runs/npc-repro-cu111/`，完整日志见 `repro/setup-logs/24-smoke-cu111.log`。同核心版本的 CPU 构建也通过四阶段测试。CUDA 结果用于验证流程与数值，样本量和训练轮数均为最小测试配置。

Windows 已用这份 `environment.yml` 从空环境创建并检查依赖、版本和 CUDA 张量运算。重建使用本机已校验的 wheel 缓存，详见 `25-recreate-from-yaml.log` 和 `26-recreated-env-verify.log`。Linux 已验证 x86-64 Conda 解析和两个 CUDA wheel 的官方索引条目；实际 Linux 运行需要在远程服务器上按上述步骤验证。
