# distillation 知识蒸馏模型压缩服务（YOLO 目标检测）

## 1. 项目简介

本项目是「轻量化平台（lighten）」下负责 **知识蒸馏（Knowledge Distillation, KD）** 的微服务，基于 YOLOv3 系列目标检测框架，将**大模型（教师网络）**的知识迁移到**小模型（学生网络）**，在尽量保持检测精度的同时压缩模型体积、提升推理速度。

典型场景为 **无人机（UAV）视角的车辆检测**（单类别 `car`），也支持手部检测（oxfordhand）等其它数据集。

> ⚠️ **命名说明**：本服务对外路由名带 `classify`（`/lighten_classify_distill/...`），但**实际任务是目标检测（Detection），不是分类**。这是上游脚手架的历史遗留命名，使用与对接时请注意。

核心能力：
- 教师网络 / 学生网络独立训练（finetune）
- 知识蒸馏：提供 **7 种 KD 策略**（KDstr 1–7，涵盖基于响应/特征的知识迁移）
- 蒸馏后自动产出可部署检测包（面向 TX2 等边缘设备）

上游框架源自 YOLOv3 模型压缩多数据集训练方案（`SpursLipu/YOLOv3-ModelCompression-MultidatasetTraining` 一脉），并复用本仓库 `yolov3_mobilenet_car` 等子项目的 `Server/` 服务脚手架。

## 2. 目录结构

```
distillation/
├── run.py                 # Flask 服务入口，监听 8080，暴露 /lighten_classify_distill/* 接口
├── distill.py             # 服务核心：Distillator 类，编排 教师训练→学生训练→蒸馏→测试→打包
├── distill_cfg.cfg        # 蒸馏任务默认配置（Model / Train / Distill 三段）
├── debug.py               # 一键脚本：训练教师→训练学生→蒸馏→测试→产出部署包
├── train.py               # 训练主程序：train_instance / distill_instance（import net_def）
├── model.py               # 训练模块变体（与 train.py 近似，实验/旧版本，不参与主链路）
├── net_def.py             # YOLO(Darknet) 网络结构定义（create_modules / Darknet）
├── test.py                # 测试工具：test_instance → 计算 mAP / 模型大小 / 参数量
├── test_read.py           # 从训练日志解析三种模型（heavy/light/distill）的 mAP
├── weighd_show            # 示例文档：教师/学生权重与 cfg 的推荐组合（hand / car）
├── cfg/                   # 各 backbone / 数据集的 .cfg 网络定义
│   ├── yolov3/            #   yolov3-UAV.cfg（教师，UAV 车辆）
│   ├── yolov3-mobilenet/  #   yolov3-mobilenet-UAV.cfg（学生，UAV 车辆，部署默认）
│   ├── prune_0.5_yolov3-hand.cfg    #   手部检测学生（剪枝后）
│   ├── prune_0.6_yolov3-mobilenet-UAV.cfg
│   └── yolov3tiny / yolov4 / ...     #   其它 backbone
├── data/                  # 数据集配置（.data/.names）与图像/标注
│   ├── car/               #   默认数据集：UAV 车辆检测（单类 car），详见 data/car/README.md
│   ├── car.data / car.names
│   ├── oxfordhand.data / oxfordhand.names   # 手部检测数据集配置
│   └── coco / bdd100k / dior / visdrone / screw / UAV_Samples_label 等 .data/.names
├── weights/               # 基础与示例权重 + 下载脚本
│   ├── download_yolov3_weights.sh
│   ├── yolov3-608.weights / yolov3-mobilenet.weights   # 官方/基础权重
│   ├── hand-last.pt / stu-last.pt / last.pt            # 训练产物示例权重
│   └── yolov3_mobilenet_car_regular_pruning_0.6percent.weights  # 剪枝后学生权重
├── package/               # 部署模板（蒸馏完成后整体拷贝到 Tasks/<task>/package）
│   ├── main.py            #   部署检测入口（输入图片路径 xml → 输出检测 xml + 可选可视化）
│   ├── 开发说明_必读.md
│   ├── detect_cfg.cfg
│   └── model/             #   推理代码 + 权重 + cfg：logic/(CarDetection 等)
├── Server/                # 服务框架：Algorithms(抽象基类) / getServerIP / utils
├── utils/                 # 训练工具集：datasets / layers / prune_utils / quantized_* / torch_utils
├── demo/                  # 示例图片 + 对应 xml（推理 IO 样例）
├── Tasks/                 # 任务产物目录（运行时生成，初始为空）
├── runs/                  # TensorBoard 日志（运行时生成）
└── requirements.txt       # Python 依赖
```

> 根目录另有 `test.new.py` 等开发/实验脚本，不参与 Flask 服务主链路。

## 3. 环境依赖

- Python 3.x
- PyTorch >= 1.5.1 + torchvision
- numpy==1.17（已固定版本，注意与较新 PyTorch 的兼容）
- opencv-python, matplotlib, pillow, scipy, tqdm, tensorboard
- pycocotools（`pip install git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI`）
- Flask, flask-cors（服务化接口）

安装：

```bash
pip install -U -r requirements.txt
```

## 4. 数据集

默认使用 `data/car` 数据集——**UAV（无人机）视角的车辆检测**，单类别 `car`，YOLO 格式，统一 640×360。规模、划分与格式详见 **`data/car/README.md`**。

`data/` 下其余 `.data` / `.names` 为上游多数据集配置，可按需启用：
- **oxfordhand**：手部检测（旧版训练默认数据集，见 `weighd_show` 中的 hand 示例）
- coco / bdd100k / dior / visdrone / screw / UAV_Samples_label 等

### 4.1 下载 car-uav 数据集（ModelScope）

无人机视角的车辆检测数据可来自 ModelScope 上的 **car-uav（汽车-无人机视角）** 数据集（与本项目默认的 `data/car` 同源/同类）：

> 数据集地址：<https://www.modelscope.cn/datasets/learnai2/car-uav/files>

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

> 下载后若数据集非 YOLO 格式，需按本项目规范（`class cx cy w h`，中心点 + 宽高相对整图归一化到 [0,1]，类别 `0 = car`）转换为 `images/<split>/` + `labels/<split>/` 结构；随后新建对应的 `.data` / `.names`（参考 `data/car/car.data`、`data/car/car.names`），将 `train` / `valid` 指向该数据集的清单文件，即可在 `train.py` / `distill.py` 流程中使用。

## 5. 模型权重

蒸馏以「教师权重 + 学生权重」为输入，相关信息在 `distill_cfg.cfg` 的 `[Model]` 段指定（`t_weights` / `weights`）。

`weights/` 已附带若干权重：
- `yolov3-608.weights`：官方 YOLOv3 权重（常作教师）
- `yolov3-mobilenet.weights`：YOLOv3-MobileNet 基础权重（常作学生）
- `yolov3_mobilenet_car_regular_pruning_0.6percent.weights`：剪枝后的学生权重（可直接蒸馏起点）
- `hand-last.pt` / `stu-last.pt` / `last.pt`：历史训练产物示例
- `download_yolov3_weights.sh`：YOLOv3 权重下载辅助脚本

权重文件体积大，建议不纳入版本管理。

### 5.1 下载蒸馏预训练权重（ModelScope）

本项目配套的**蒸馏检测预训练模型**已发布在 ModelScope，可直接拉取作为教师/学生权重的起点：

> 模型地址：<https://www.modelscope.cn/models/learnai2/distill-det-model>

下载方式任选其一（模型 ID 为 `learnai2/distill-det-model`）：

**方式一：命令行工具（推荐）**

```bash
pip install modelscope
modelscope download --model learnai2/distill-det-model --local_dir ./weights
```

**方式二：Git 克隆（需先安装 Git LFS）**

```bash
git lfs install
git clone https://www.modelscope.cn/models/learnai2/distill-det-model.git ./weights/distill-det-model
```

**方式三：Python SDK**

```python
from modelscope import snapshot_download

snapshot_download('learnai2/distill-det-model', local_dir='./weights')
```

> 下载后请将所需权重按 `distill_cfg.cfg` 的 `[Model]` 段（`weights` 学生 / `t_weights` 教师）指向对应文件，必要时结合 `cfg` / `t_cfg` 指定网络结构。

## 6. 知识蒸馏能力

### 6.1 蒸馏流程（Distillator.distill_model）

一次蒸馏任务依次执行：
1. **训练教师网络（heavy）**：`train_instance(..., 'heavy')`，从 `t_weights` + `t_cfg` finetune。
2. **训练学生网络（light）**：`train_instance(..., 'light')`，从 `weights` + `cfg` finetune。
3. **蒸馏（distill）**：`distill_instance(...)`，以学生 `light_model/best.pt` 为起点、教师 `heavy_model/best.pt` 为指导，按 `KD_str` 策略训练，产物在 `distill_model/best.pt`。
4. **测试**：解析三套模型（heavy/light/distill）训练日志中的 mAP。
5. **打包**：拷贝 `package/` 与 `demo/`，并将 `distill_model/best.pt` 与对应 `cfg` 注入部署包。

### 6.2 KD 策略（KDstr 1–7）

`[Distill]` 段的 `KD_str` 选择知识迁移方式，编号 1–7（默认 1），覆盖：
- **基于响应（logit / soft target）** 的蒸馏（如 KDstr 1）
- **基于特征（feature）** 的蒸馏（如 KDstr 4–7，对齐教师/学生中间层特征）
- 及其组合/正则化变体（如 KDstr 2 引入额外正则项）

> 具体每种策略的损失函数在 `train.py` 的 `compute_lost_KD1..7` 中实现。

### 6.3 教师 / 学生网络

`[Model]` 段可指定 backbone（自带上/下任选）：
`yolov3` / `yolov3tiny` / `yolov3tiny-mobilenet-small` / `yolov3-mobilenet` / `yolov4`。

推荐组合（来自 `weighd_show`）：

| 数据集 | 角色 | 权重 | cfg |
|---|---|---|---|
| 手部 (hand) | 学生 | `weights/hand-last.pt` | `cfg/prune_0.5_yolov3-hand.cfg` |
| 手部 (hand) | 教师 | `weights/yolov3-608.weights` | `cfg/yolov3/yolov3-hand.cfg` |
| 车辆 (car) | 学生 | `weights/yolov3_mobilenet_car_regular_pruning_0.6percent.weights` | `cfg/yolov3-mobilenet/yolov3-mobilenet-UAV.cfg` |
| 车辆 (car) | 教师 | `weights/last.pt` | `cfg/yolov3/yolov3-UAV.cfg` |

> 建议：学生网络与教师网络选取**相同接口的网络**，并以**轻量化后的模型作为学生网络**。

## 7. 配置文件 distill_cfg.cfg 详解

```ini
[Model]
own_heavy_model = False          # 是否自带教师模型；False 时取下方 heavy_model
heavy_model = yolov3             # 教师 backbone
own_light_model = False          # 是否自带学生模型；False 时取下方 light_model
light_model = yolov3             # 学生 backbone
weights = weights/yolov3-mobilenet.weights   # 学生初始化权重
t_weights = weights/yolov3-608.weights       # 教师权重
cfg = cfg/yolov3-mobilenet/yolov3-mobilenet-UAV.cfg  # 学生网络 cfg
t_cfg = cfg/yolov3/yolov3-UAV.cfg                    # 教师网络 cfg

[Train]
data = data/car.data             # 训练/评测数据集
epochs = 10
batch_size = 16
finetune_heavy_model = True      # 是否 finetune 教师
finetune_light_model = True      # 是否 finetune 学生

[Distill]
data = data/car.data             # 蒸馏训练数据集
epochs = 1
batch_size = 16
img_size = [320, 640]
KD_str = 1                        # KD 策略编号 1–7
```

## 8. 服务接口（REST，端口 8080）

启动：

```bash
python run.py
```

`run.py` 监听 **8080**（由 `Server/getServerIP.get_host_ip()` 取本机 IP），暴露以下端点（前缀 `/lighten_classify_distill`）：

| 端点 | 方法 | 作用 |
|---|---|---|
| `/lighten_classify_distill/upload_cfg/` | POST | 上传任务配置（覆盖 `cache/user.cfg` 并 reload） |
| `/lighten_classify_distill/check_task_name/` | POST | 校验任务名；不存在则实例化 `Distillator(task_name, 'distill_cfg.cfg')` |
| `/lighten_classify_distill/` | POST | 启动蒸馏任务（`distiller.distillation()`，后台线程） |
| `/lighten_classify_distill/` | GET | 查询模型信息（task_type / state / 压缩前后精度与大小） |
| `/` | GET | 健康检查，返回 `lighten_classify_distill` |

任务产物位于 `Tasks/<hash(task_name)>/`（见第 10 节）。

> 注：权重通过 `distill_cfg.cfg` 中的路径引用，服务不单独提供上传权重的接口；独立运行时请确保 `weights/` 下存在对应权重文件。

## 9. 使用方式

### 9.1 一键蒸馏（debug.py）

直接执行即可跑通完整链路（教师→学生→蒸馏→测试→打包）：

```bash
python debug.py
```

脚本内部创建 `Distillator('你好测试')` 并调用 `distillation()`。（`time.sleep(2000)` 仅为示例等待，实际执行请按日志判断完成。）

### 9.2 命令行训练 / 蒸馏（train.py）

基于 `train.py` 的通用指令（参数由 `distill_cfg.cfg` 读取，亦可命令行覆盖）：

```bash
# 训练教师 / 学生
python train.py --cfg cfg/yolov3/yolov3-UAV.cfg --data data/car.data \
                --weights weights/yolov3-608.weights --epochs 10 --batch-size 16 -pt
# 蒸馏（指定教师 cfg / 权重 与 KD 策略）
python train.py --cfg cfg/yolov3-mobilenet/yolov3-mobilenet-UAV.cfg \
                --t_cfg cfg/yolov3/yolov3-UAV.cfg --data data/car.data \
                --weights weights/yolov3-mobilenet.weights \
                --t_weights weights/yolov3-608.weights --KDstr 1 --epochs 1
```

### 9.3 启动服务并调用

见第 8 节。典型流程：上传配置 → `check_task_name` 创建任务 → POST 根路径启动 → GET 轮询进度与结果。

### 9.4 部署与推理（package/main.py）

蒸馏完成后，进入该任务的部署包执行检测：

```bash
cd Tasks/<task_name>/package
# 仅输出检测 xml
python main.py ../demo/img43.xml
# 额外输出可视化检测结果图片
python main.py ../demo/img43.xml true
```

`main.py` 读取输入 xml（指定输入图片路径与输出路径），调用 `model/logic/CarDetection` 完成推理，输出带检测框的 xml（可选可视化 jpg）。部署包默认面向 **TX2**，检测速度为百毫秒级。

## 10. 任务产物（Tasks/）

每个任务在 `Tasks/<hash(task_name)>/` 下生成：

- `heavy_model/`：教师网络训练产物（`best.pt` / `last.pt` / 训练日志 `log.txt`）
- `light_model/`：学生网络训练产物
- `distill_model/`：蒸馏后权重 `best.pt` 与日志 `log.txt`
- `package/`：可部署检测包（已注入 `best.pt` 与 `yolov3-mobilenet-UAV.cfg`）
- `demo/`：示例图片与 xml

## 11. 注意事项

- 服务实际端口为 **8080**（非 `yolov3_mobilenet_car` 子项目的 8086）。
- 路由名中的 `classify` 为历史命名，**本服务做的是目标检测（Detection）**。
- 部署包在打包时固定拷贝 `yolov3-mobilenet-UAV.cfg` 到 `package/model/logic/`，若学生网络不是该结构，需相应调整 `copy_tree()` 或部署包配置。
- `numpy==1.17` 已固定，安装较新 PyTorch 时如遇兼容性告警请留意。
- `Tasks/` 与 `runs/` 为运行时生成，可清空重建。

## 12. .gitignore 建议

```
Tasks/
runs/
cache/
__pycache__/
.idea/
weights/
data/car/images/
data/car/labels/
*.pyc
```
