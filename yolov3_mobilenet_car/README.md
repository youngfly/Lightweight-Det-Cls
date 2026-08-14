# yolov3_mobilenet_car 车辆检测模型压缩服务

## 1. 项目简介

本项目是一个 **YOLOv3-MobileNet 车辆检测模型的压缩（剪枝 / 量化 / 蒸馏）服务**。它在 [SpursLipu/YOLOv3-ModelCompression-MultidatasetTraining-Multibackbone](https://github.com/SpursLipu/YOLOv3v4-ModelCompression-MultidatasetTraining-Multibackbone) 的基础上封装了 Flask 服务化接口，使其可作为「轻量化平台（lighten）」的检测域微服务被统一调度。

核心能力：
- 车辆检测训练（YOLOv3-MobileNet backbone）
- 模型剪枝（默认规整剪枝 `regular_prune`，另含多种算法）
- 模型量化（BNN / BWN / Dorefa / Google 定点）
- 模型蒸馏（KDstr 1–7）

> 上游原仓库的完整算法说明、多数据集 / 多 backbone 支持与实验数据见 `readme_old.md`。

## 2. 目录结构

```
yolov3_mobilenet_car/
├── run.py                 # Flask 服务入口，监听 8086，暴露 /increment/* 接口
├── pruning.py             # 服务核心：Pruner 类，编排 训练→剪枝→微调→对比→打包
├── regular_prune.py       # 规整剪枝算法（服务实际调用）
├── train.py / models.py   # 训练主程序与模型构建（含量化层 BWN/BNN/Dorefa/Google）
├── debug.py               # 一键脚本：训练大模型→剪枝→输出前后对比
├── config.py              # Flask app 与内网编排后端地址配置
├── prune_cfg.cfg          # 剪枝任务默认配置
├── prune_algorithm/       # 其余剪枝算法：normal / shortcut / slim / layer / layer_channel
├── package/               # 部署模板（main.py 为剪枝后模型的检测入口）
│   ├── main.py            #   部署检测入口
│   ├── 开发说明_必读.md
│   └── model/             #   量化模块（quantized_dorefa / google / lowbit 等）
├── Server/                # 服务框架：Algorithms(抽象基类) / getServerIP / utils
├── cfg/                   # 各 backbone 的 .cfg 网络定义（yolov3 / yolov3-mobilenet / yolov4 …）
├── utils/                 # 训练工具集 + 量化模块（quantized_dorefa / google / lowbit）
├── data/                  # 数据集配置（.data/.names）与 car 车辆数据集
│   └── car/               # 车辆检测数据集（单类 car），详见 data/car/README.md
├── weights/               # 基础模型权重目录（当前仅含 download_yolov3_weights.sh）
├── demo/                  # 示例图片
├── Tasks/                 # 任务产物目录（运行时生成，初始为空）
├── requirements.txt       # Python 依赖
├── 剪枝.docx              # 剪枝说明书（高层流程）
├── 剪枝接口文档.txt        # 接口与目录说明
└── readme_old.md          # 上游原仓库 README（完整算法 / 数据集 / 实验）
```

> 根目录另有 `compare.py / convert.py / detect.py / test.py / my_detection.py / test_convert.py` 等开发期工具脚本，以及 `pruning2.py / pruningnew.py / train_zyg.py / Algorithms.py` 等实验或旧版本脚本，均不参与 Flask 服务主链路。

## 3. 环境依赖

- Python 3.x
- PyTorch >= 1.2 + torchvision
- numpy, opencv-python, matplotlib, pycocotools, tqdm, future, Pillow
- Flask, flask-cors, requests（服务化接口）

安装：

```bash
pip install -r requirements.txt
```

（上游原始依赖说明另见 `readme.txt`。）

## 4. 数据集

默认使用 `data/car` 车辆检测数据集（单类别 `car`，YOLO 格式，统一 640×360）。规模、划分与格式详见 **`data/car/README.md`**。

`data/` 下其余 `.data` / `.names` 为上游多数据集（coco / bdd100k / dior / visdrone / oxfordhand / UAV 等）的配置，可按需启用。

### 4.1 下载 car-uav 数据集（ModelScope）

除本地 `data/car` 外，无人机/航拍视角的车辆检测数据可来自 ModelScope 上的 **car-uav（汽车-无人机视角）** 数据集：

> 数据集地址：<https://www.modelscope.cn/datasets/learnai2/car-uav>

下载方式任选其一（数据集 ID 为 `learnai2/car-uav`）：

**方式一：命令行工具（推荐）**

```bash
pip install modelscope
modelscope download --dataset learnai2/car-uav --local_dir ./data/car-uav
```

**方式二：Git 克隆（需先安装 Git LFS）**

```bash
git lfs install
git clone https://www.modelscope.cn/datasets/learnai2/car-uav.git ./data/car-uav
```

**方式三：Python SDK**

```python
from modelscope import dataset_snapshot_download

dataset_snapshot_download('learnai2/car-uav', local_dir='./data/car-uav')
```

> 下载后若数据集非 YOLO 格式，需按本项目规范（`class cx cy w h`，中心点 + 宽高相对整图归一化到 [0,1]，类别 `0 = car`）转换为 `images/<split>/` + `labels/<split>/` 结构；随后新建对应的 `.data` / `.names`（参考 `data/car/car.data`、`data/car/car.names`），将 `train` / `valid` 分别指向该数据集的清单文件，即可在 `train.py` / `regular_prune.py` / `debug.py` 等流程中使用。

## 5. 模型权重

剪枝 / 训练以基础权重为输入，存放在 `weights/`。

当前目录仅含 `download_yolov3_weights.sh` 下载脚本，**实际预训练权重需自行准备**（如 yolov3-mobilenet 等，参考 `readme_old.md` 中的下载链接）。权重文件体积大，建议不纳入版本管理。

## 6. 模型压缩能力

### 6.1 剪枝
- **规整剪枝（regular_prune，服务默认）**：剪后 filter 数为 8 的倍数，专为硬件部署设计，无需微调，支持 mobilenet 系列。
- 正常剪枝 / 极限剪枝(shortcut) / 极限剪枝2(slim) / 层剪枝 / 层通道剪枝：见 `prune_algorithm/`，各有压缩率与精度权衡（详见 `readme_old.md` 第三节）。

稀疏化训练：`-sr --s 0.001 --prune 0` 开启；`--prune 0/1/2` 对应不同稀疏类型（正常/规整、极限、层）。

### 6.2 量化
通过 `models.py` 与 `utils/quantized_*.py` 实现：
- `--quantized 0` BNN / `--quantized 1` BWN(XNOR-Net) / `--quantized 2` Dorefa 8位定点 / `--quantized 3` Google 白皮书 8位定点
- `--qlayers` 选择量化区间（Darknet 主体 0–74）

### 6.3 蒸馏
`--t_cfg --t_weights --KDstr`（KDstr 1–7 不同蒸馏策略），以压缩前模型为 teacher、压缩后为学生网络。

## 7. 服务接口（REST，端口 8086）

启动：

```bash
python run.py
```

`run.py` 监听 **8086**（`config.py` 中的 `SERVICE_PORT=12482` 未启用），暴露以下端点：

| 端点 | 方法 | 作用 |
|---|---|---|
| `/increment/upload_cfg/` | POST | 上传任务配置（如 `prune_cfg.cfg`） |
| `/increment/upload_model/` | POST | 上传基础模型权重 |
| `/increment/create_task/` | POST | 创建任务，实例化 `Pruner` |
| `/increment/start_task/` | POST | 启动任务：训练 → 规整剪枝 → 微调 → 对比 → 打包 |
| `/increment/get_task_info` | GET | 查询任务进度与结果 |
| `/increment/check_task_name/` | POST | 校验任务名是否可用 |

任务产物位于 `Tasks/<task_name>/`：
- `heavy_model/`：原始 / 稀疏化权重与训练日志（`last.pt` / `best.pt`，每个 epoch 的测试信息）
- `light_model/`：剪枝后权重
- `package/`：可部署检测包（内含 `main.py`）

> `config.py` 中的 `dest_url` / `*_task_url` 指向内网编排后端（`192.168.30.13:12885`）。独立运行服务时后端回调可能失败，但本地产物（`Tasks/` 下文件）正常生成。

## 8. 使用方式

### 8.1 一键训练与剪枝（debug.py）
按 `剪枝.docx` 说明，直接执行：

```bash
python debug.py
```

即可完成：训练大模型 → 剪枝得到小模型 → 输出剪枝前后的 mAP / 参数量 / 推理时间对比。

### 8.2 命令行训练 / 剪枝 / 量化 / 蒸馏
基于 `train.py` 的通用指令（完整参数与多数据集示例见 `readme_old.md`）：

```bash
# 正常训练
python train.py --data data/car/car.data --batch-size 4 --cfg cfg/yolov3-mobilenet/... --weights weights/... -pt
# 稀疏化训练
python train.py ... -sr --s 0.001 --prune 0
# 规整剪枝
python regular_prune.py --cfg ... --data data/car/car.data --weights ... --percent 0.3
# BWN 量化训练
python train.py ... --quantized 1 --qlayers 63
# 蒸馏
python train.py ... --t_cfg ... --t_weights ... --KDstr 1
```

### 8.3 启动服务并调用
见第 7 节。典型流程：上传配置与模型 → 创建任务 → 启动 → 轮询进度。

### 8.4 部署与推理
任务完成后，进入该任务的部署包执行检测（据 `剪枝.docx` 与 `剪枝接口文档.txt`）：

```bash
cd Tasks/<task_name>/package
python main.py <输入(xml/图片)> true
```

## 9. 注意事项
- 服务实际端口为 **8086**（非 `config.py` 的 `SERVICE_PORT`）。
- 内网编排地址（`192.168.30.13:12885`）不可达时，服务回调静默失败，但本地产物不受影响。
- `weights/` 权重需自备，不在仓库内。
- `Tasks/` 为运行时生成，可清空重建；其下 `package/` 即部署检测入口。

## 10. .gitignore 建议

```
Tasks/
__pycache__/
.idea/
weights/
data/car/images/
data/car/labels/
data/car-uav/
*.pyc
```
