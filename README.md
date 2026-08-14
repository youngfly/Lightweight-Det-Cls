# lightweight — 模型压缩微服务工作台

> 本目录是内部「轻量化平台（**lighten**）」的**模型压缩微服务集合**。
> 四个子项目共用同一套服务脚手架 `Server/`，各自实现一个「压缩技术 × 模型域」组合，
> 对外暴露 `lighten_*` 风格的 REST 接口，由平台统一编排调用。

---

## 1. 四个项目到底是什么关系

四个子项目都是**同一个平台的微服务**，共享一份**逐字节相同的服务脚手架**：

```
            ┌──────────────────────────────────────────┐
            │    共享服务脚手架 Server/  (项目 Interface) │
            │   getServerIP.py · utils.py  md5 完全相同   │
            │   Algorithms.py → class Algorithm(ABC)     │
            │   lighten_* 路由 · 内网回调 192.168.x.x     │
            └────────────────────┬─────────────────────┘
        ┌──────────────┬────────┴────────┬──────────────┐
        ▼              ▼                 ▼              ▼
 Prune_classify_  Quantize_classify_  distillation   yolov3_mobilenet_car
       v2                 v2
 [图像分类·TF/Keras] [图像分类·TF/Keras] [目标检测·PyTorch] [目标检测·PyTorch]
   剪枝(COP)          量化              知识蒸馏          剪枝 + 量化
```

| 子项目                   | 压缩技术                        | 模型域   | 框架             | Flask 路由                     | 当前体积 |
| ------------------------ | ------------------------------- | -------- | ---------------- | ------------------------------ | -------- |
| `Prune_classify_v2`    | 剪枝（COP 滤波器级）            | 图像分类 | TensorFlow/Keras | `/lighten_classify_prune`    | 14 MB    |
| `Quantize_classify_v2` | 量化（SavedModel→TFLite）      | 图像分类 | TensorFlow/Keras | `/lighten_classify_quantize` | 4 MB     |
| `distillation`         | 知识蒸馏（YOLO）                | 目标检测 | PyTorch          | `/lighten_classify_distill`  | 737 MB   |
| `yolov3_mobilenet_car` | 剪枝 + 量化（YOLOv3-MobileNet） | 目标检测 | PyTorch          | `/lighten_detection_prune`   | 128 MB   |

> 合计约 **0.9 GB**，绝大多数为权重 / 数据集 / 任务产物，真正的源码只占几十 MB。
> 其中 `distillation/` 的 `weights/`（约 610 MB）与 `data/car/`（约 123 MB）已在根 `.gitignore` 中排除，推送到 GitHub 时不会包含，仓库实际源码约几十 MB。

### 1.1 共享脚手架的硬证据（代码级）

- 四个项目的 `Server/getServerIP.py` 与 `Server/utils.py` **md5 完全一致**（逐字节相同），作者署名 `xutao`、项目代号 `Interface`。
- 四个项目都有 `Server/Algorithms.py`，定义同一个抽象基类 `class Algorithm(metaclass=ABCMeta)`；各自的入口类都继承它：
  - `distillation/distill.py` → `class Distillator(Algorithm)`
  - `Prune_classify_v2/pruning.py` → `class Pruner(Algorithm)`
  - `Quantize_classify_v2/quantization.py` → `class Quantizer(Algorithm)`
  - `yolov3_mobilenet_car/pruning.py` → `class Pruner(Algorithm)`
- 四个 `run.py` 都 `from Server.Algorithms import TaskStates` + `from Server.getServerIP import get_host_ip` + `from Server.utils import make_folder`，且路由前缀统一为 `lighten_*`，均回调内网 `192.168.x.x` 的编排后端（独立运行时该回调会静默失败，但本地产物不受影响）。

### 1.2 两个子家族

按「模型域 / 框架」可分为两组，组内共享更多代码：

- **图像分类组（TF/Keras）**：`Prune_classify_v2` 与 `Quantize_classify_v2`。
  两者是平行的两个压缩技术（剪枝 / 量化），代码结构相似：`config.py`、`cache/user.cfg`、`Server/`，以及各自的剪枝 / 量化配置文件。
- **目标检测组（PyTorch / YOLO）**：`distillation` 与 `yolov3_mobilenet_car`。
  两者 **`package/` 部署模板逐文件一致**（`main.py`、`Config.py`、`model/logic/CarDetection.py`、`Detection.py`、`layers.py`、`models.py`、`quantized_dorefa/google/lowbit.py`、`yolo_utils.py`、`yolov3-mobilenet-UAV.cfg`、`car.data/names`、`开发说明_必读.md`…），都源自 `SpursLipu/YOLOv3-ModelCompression-MultidatasetTraining` 系的 YOLO 代码。

### 1.3 `yolov3_mobilenet_car` 与另外三个的关系

- **↔ `distillation`（最亲近的兄弟）**：同属检测域 / PyTorch / YOLO，共用 `package/` 部署模板；区别仅在压缩技术（蒸馏 vs 剪枝+量化）。
- **↔ `Prune_classify_v2`（同技术、不同域）**：都是「剪枝服务」，但一个剪分类 CNN（TF/Keras），一个剪检测 YOLO（PyTorch）。`pruning.py` 是活跃版，`pruning2.py` / `pruningnew.py` 是其未被引用的实验变种。
- **↔ `Quantize_classify_v2`（量化能力跨域搬运）**：`yolov3_mobilenet_car/package/model/logic/` 自带 `quantized_dorefa.py`、`quantized_google.py`、`quantized_lowbit.py` 三个量化模块——相当于把分类侧 Quantize 的量化能力搬到了检测模型上。
- ⚠️ 命名坑：`distillation` 的路由叫 `lighten_classify_distill`，但它实际是**检测**任务（package 里是 `CarDetection`），命名与真实域不一致。

---

## 2. 各项目详解

### 2.1 Quantize_classify_v2 

图像分类模型的**量化服务**：把 Keras/TF `SavedModel` 转为 TFLite 量化模型，并对比体积与精度。

- 入口：`run.py`（Flask，监听 **8086**；注意 `config.py` 里的 `SERVICE_PORT=12482` 实际未生效）
- 核心：`quantization.py`（`Quantizer` 类，5 步量化编排）、`model_code/quantize_model.py`（浮点 + 量化两段转换）
- 权重生成：`model_code/pre_model.py`（resnet18 本地构建；resnet50/101/vgg16 需联网下载 ImageNet 权重）
- 大目录：`Model/` 不包含在仓库中（纯运行时输入数据），运行前需 `python model_code/pre_model.py` 生成
- 仓库内另含 `quantization.bak.py` 与 `cache/model.pth` 两个非必需文件

### 2.2 Prune_classify_v2

基于 **COP（Correlation-Based Filter-Level Pruning）** 算法的卷积网络剪枝工程，封装为剪枝微服务。

- 入口：`run.py`（Flask 8086）
- 核心：`pruning.py`（`Pruner`）→ `model_utils/auto_prune.py` + `prune_algorithm/*`（COP 实现，上游 [ZJULearning/COP](https://github.com/ZJULearning/COP)）
- 网络：`networks/`（vgg11/16、resnet18/32、mobilenet_for_cifar/imagenet）+ `datasets/`（cifar10/100、imagenet）
- 大目录：`resnet32-cifar10-model/`（13MB，训练产物）

### 2.3 distillation 

YOLO 目标检测的**知识蒸馏**服务（蒸馏 student / teacher 网络）。

- 入口：`run.py`（Flask，监听 **8080**，`/lighten_classify_distill/`）
- 核心：`distill.py`（`Distillator`）、`model.py` / `net_def.py`（YOLO 结构）、`train.py`
- 大目录：`weights/`（基础权重）、`data/`（含 `car` 与 `hand` 数据集）
- 部署模板：`package/`（与 yolov3 一致）

### 2.4 yolov3_mobilenet_car 

YOLOv3-MobileNet **车辆检测**的剪枝 + 量化服务（fork 自 `SpursLipu/YOLOv3-ModelCompression-MultidatasetTraining`）。

- 入口：`run.py`（Flask 8086，`/lighten_detection_prune/`）
- 核心：`pruning.py`（`Pruner`，活跃）→ 调用 `regular_prune.py`；`prune_algorithm/`（normal/regular/shortcut/slim/layer/layer_channel 多种剪枝）
- 大目录：`weights/`（基础权重）、`data/car/`（车辆数据集，详见 `data/car/README.md`）
- 任务产物：`Tasks/`（运行时生成 heavy/light 模型 + 部署包，初始为空）
- 部署模板：`package/`（与 distillation 一致）

---

## 3. 仓库 .gitignore（已创建于仓库根目录）

为上传 GitHub，仓库根目录已提供 `.gitignore`，排除各项目的大体积运行时数据（权重 / 数据集 / 任务产物），仅提交源码与小型配置。

```gitignore
# 共享脚手架无关的运行期产物与元数据
.idea/
__pycache__/
*.pyc
*.bak

# 各项目的大体积运行时数据（可经脚本/接口重建，不纳入版本管理）
Quantize_classify_v2/Model/
Quantize_classify_v2/cache/
Prune_classify_v2/resnet32-cifar10-model/
Prune_classify_v2/cache/
distillation/weights/
distillation/data/car/
distillation/Tasks/
distillation/runs/
yolov3_mobilenet_car/Tasks/
yolov3_mobilenet_car/runs/
yolov3_mobilenet_car/weights/
yolov3_mobilenet_car/data/car/images/
yolov3_mobilenet_car/data/car/labels/
```

> 说明：`distillation/data/car/` 与 `distillation/weights/` 等为大体积数据集 / 权重目录，已按要求忽略；
> `distillation/data/` 根目录下的小型 `.data` / `.names` 配置、各项目的 `cfg/` 与源码仍会被正常提交。
> 大目录多为可再生的运行时产物 / 数据集；瘦身仓库请用 `.gitignore` 排除，而非删除本地文件。

---

## 4. 通用运行约定

- 所有服务均用 `python run.py` 启动，监听本机 IP（由 `getServerIP.py` 自动探测），端口各异（8080 / 8086）。
- 服务由「轻量化平台」统一编排：先 `upload_cfg/` 上传配置 → `check_task_name/` 校验 → 主接口提交任务 → 完成后回调内网后端。
  独立运行时无后端，回调会静默失败，但本地 `Tasks/<task>/` 产物正常生成。
- 各服务产物统一落在 `Tasks/<task_name>/`（heavy_model / light_model + 压缩信息）。

---

## 5. 目录总览

```
lightweight/
├── README.md                      # 本文件（工作台总览 + 关系图）
├── .gitignore                     # 上传 GitHub 用，排除大体积权重/数据集
├── distillation/                  # 检测(YOLO)·知识蒸馏   [737 MB，权重/数据集已 gitignore]
├── Prune_classify_v2/             # 分类·剪枝(COP)       [14 MB]
├── Quantize_classify_v2/          # 分类·量化             [4 MB]
└── yolov3_mobilenet_car/          # 检测(YOLO)·剪枝+量化  [128 MB]
```
