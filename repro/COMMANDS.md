# NPC 复现操作记录

运行日期 2026-11-27，所有项目命令以包含 `README.md` 的内层 `NPC-main` 为起点。每条训练命令的实参、工作目录、日志和版本保存在运行目录和 `setup-logs/`。

## 数据检查

- CIFAR-10 包含 5 个训练批次、测试批次及元数据。torchvision 的原始批次完整性校验通过，确认 50,000 张训练图和 10,000 张测试图。
- CIFAR-100 的 `train`、`test`、`meta` 的 MD5 与本地 torchvision 定义一致。官方 NPC 入口没有 `CIFAR100` 配置。
- Animal10N 有 `training` 和 `testing`，实际分别有 49,999、4,999 张 JPG，各比它的 `readme.txt` 少 1 张。官方 NPC 入口没有 `Animal10N` 配置。
- 本次只以 `download=False` 读取本地 CIFAR-10，没有启动会下载多套数据的 `generate_noisy_data.py`。实际抽样数量和噪声结果见各次完整日志，400 张训练来源样本实际有 75 张标签改变。

## Conda、包与 CUDA

```powershell
conda info --envs
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv
conda create --offline -n npc-repro python=3.8.20 pip=24.3.1 -y
conda create --override-channels -c https://repo.anaconda.com/pkgs/main -n npc-repro python=3.8.20 pip=24.3.1 -y
conda create --override-channels -c https://conda.anaconda.org/conda-forge -n npc-repro python=3.8.20 pip=24.3.1 -y
conda env create --dry-run -n npc-repro-config-check -f environment.yml
```

`01` 离线源缓存缺包，`03` 从 defaults 找不到 `pip=24.3.1`，`04` 从官方 conda-forge 成功。GPU 大文件的代理下载在约 291 MB 处中断。CPU 先行运行时选择官方 CPU wheel，最后用已校验的官方 CUDA wheel 更新环境。

```powershell
$cache = 'I:\anaconda3\pkgs\npc-repro-wheels'
$npcPython = 'I:\anaconda3\envs\npc-repro\python.exe'
# 首次 CPU 安装尝试，代理下载缓慢后停止
& $npcPython -m pip --isolated --no-input install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.txt 'torch==1.9.0+cpu' 'torchvision==0.10.0+cpu' --find-links https://download.pytorch.org/whl/torch_stable.html
& $npcPython -m pip --isolated --no-input download --index-url https://pypi.org/simple --only-binary=:all: --dest "$cache\pypi" -r requirements.txt 'typing-extensions==4.13.2'
# 官方 CPU wheel 直连下载
curl.exe --noproxy '*' --fail --location --retry 2 --output "$cache\cpu\torch-1.9.0+cpu-cp38-cp38-win_amd64.whl" 'https://download.pytorch.org/whl/cpu/torch-1.9.0%2Bcpu-cp38-cp38-win_amd64.whl?npc_cpu_direct=1'
curl.exe --noproxy '*' -fsSL --retry 2 -o "$cache\cpu\torchvision-0.10.0+cpu-cp38-cp38-win_amd64.whl" 'https://download.pytorch.org/whl/cpu/torchvision-0.10.0%2Bcpu-cp38-cp38-win_amd64.whl'
# 先用本地相同版本 wheel 加 PyPI，之后从已缓存 wheel 补齐
$env:NO_PROXY = 'pypi.org,files.pythonhosted.org,download.pytorch.org'
& $npcPython -m pip --isolated --no-input install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.txt "$cache\cpu\torch-1.9.0+cpu-cp38-cp38-win_amd64.whl" "$cache\cpu\torchvision-0.10.0+cpu-cp38-cp38-win_amd64.whl"
conda run -n npc-repro --no-capture-output python -m pip --isolated --no-input install --no-index --only-binary=:all: --find-links "$cache\pypi" --find-links "$cache\cpu" -r requirements.txt 'torch==1.9.0+cpu' 'torchvision==0.10.0+cpu'
conda run -n npc-repro --no-capture-output python -m pip check
```

CUDA 主 wheel 用下列命令尝试单连接下载和分段下载。成功的分段脚本用 `curl.exe --noproxy '*'` 发起 20 路 64 MiB Range 请求，逐段验证 HTTP 206 和长度，最后拼接。两份 CUDA wheel 均与 PyTorch 索引的 SHA256 一致，见 `12`、`20`。

```powershell
$url = 'https://download.pytorch.org/whl/cu111/torch-1.9.0%2Bcu111-cp38-cp38-win_amd64.whl'
curl.exe --fail --location --retry 3 --retry-delay 3 --connect-timeout 20 --continue-at - --output "$cache\torch-1.9.0+cu111-cp38-cp38-win_amd64.whl" $url
python -u "$cache\download_ranges.py"
python -u "$cache\download_ranges_direct.py"
curl.exe --noproxy '*' --fail --location --retry 2 --retry-delay 2 --connect-timeout 20 --continue-at - --output "$cache\direct\torch-1.9.0+cu111-cp38-cp38-win_amd64.whl" "${url}?npc_single_direct=1"
curl.exe --noproxy '*' -fsSL --retry 2 -o "$cache\torchvision-0.10.0+cu111-cp38-cp38-win_amd64.whl" 'https://download.pytorch.org/whl/cu111/torchvision-0.10.0%2Bcu111-cp38-cp38-win_amd64.whl'
Get-FileHash -Algorithm SHA256 -LiteralPath "$cache\ranges\torch-1.9.0+cu111-cp38-cp38-win_amd64.whl", "$cache\torchvision-0.10.0+cu111-cp38-cp38-win_amd64.whl"
Copy-Item -LiteralPath "$cache\torchvision-0.10.0+cu111-cp38-cp38-win_amd64.whl" -Destination "$cache\ranges\"
```

缓存避免 YAML 重建重复传输 3.13 GB 的 wheel。下列覆盖仅用于这次安装进程。

```powershell
$env:PIP_CONFIG_FILE = 'NUL'
$env:PIP_NO_INDEX = '1'
$env:PIP_ONLY_BINARY = ':all:'
$env:PIP_FIND_LINKS = "$cache\pypi $cache\ranges"
conda env update -n npc-repro -f environment.yml
conda run -n npc-repro --no-capture-output python -m pip check
conda env create -n npc-repro-config-check -f environment.yml -y
conda run -n npc-repro-config-check --no-capture-output python -m pip check
```

主环境的 CUDA import 和卷积检查见 `23`，重建环境检查了版本并执行 CUDA 张量求和，见 `26`。实际 pip 版本列表见 `27-pip-freeze.txt`。Linux x86-64 在 Windows 上模拟 Conda 解析时，显式设置了 Linux `__glibc` 虚拟包。真实 Linux 服务器的 Conda 会直接检测本机 glibc。

```powershell
$env:CONDA_SUBDIR = 'linux-64'
conda env create --dry-run -n npc-repro-linux-config-check -f environment.yml
$env:CONDA_OVERRIDE_GLIBC = '2.28'
conda env create --dry-run -n npc-repro-linux-config-check -f environment.yml
```

## 各次四阶段命令

```powershell
# 预检，didicm 缺 scipy，复用 fmlnl 完成预检；两个环境均仅读取
conda run -n didicm --no-capture-output python -u repro/smoke.py --dataset-root ..\..\DATASETS --run-dir repro/runs/preflight-cu121 --gpu 0
conda run -n fmlnl --no-capture-output python -u repro/smoke.py --dataset-root ..\..\DATASETS --run-dir repro/runs/preflight-cu121 --gpu 0
# 官方版本，独立环境 CPU 与 CUDA 11.1
conda run -n npc-repro --no-capture-output python -u repro/smoke.py --dataset-root ..\..\DATASETS --run-dir repro/runs/npc-repro-cpu --gpu -1
conda run -n npc-repro --no-capture-output python -u repro/smoke.py --dataset-root ..\..\DATASETS --run-dir repro/runs/npc-repro-cu111 --gpu 0
```

上述四次命令按顺序抓取到 `setup-logs/08-preflight-cu121.log`、`09-preflight-cu121.log`、`18-smoke-cpu.log`、`24-smoke-cu111.log`。每次成功运行的 `01-classifier.log`、`02-knn-prior.log` 和 `03-04-cvae-and-test.log` 开头均包含实际执行的原始脚本命令。

源码兼容性、CLI 与输出改动见 `ENV_SETUP_GUIDE.md`；`source-sha256.txt` 记录了五个改动文件的修改前后哈希。

从空环境重建验证后，删除了临时检查环境和未完成的下载副本，完整的已校验 wheel 缓存仍可用于复装。

```powershell
conda run -n npc-repro --no-capture-output python -m pip freeze
conda env remove --prefix 'I:\anaconda3\envs\npc-repro-config-check' -y
conda info --envs
```
