# Prune_classify_v2

基于 **COP（Correlation-Based Filter-Level Pruning，基于相关性的滤波器级剪枝）** 算法的卷积神经网络剪枝工程，并封装为一个可远程调用的「模型剪枝」服务。

- **算法核心**：`model_utils/auto_prune.py` + `prune_algorithm/*`，实现 IJCAI 2019 论文 [COP: Customized Deep Model Compression via Regularized Correlation-Based Filter-Level Pruning](https://arxiv.org/abs/1906.10337) 的滤波器重要性评估与裁剪。
- **服务封装**：`run.py` + `pruning.py` + `Server/*`，把「训练原始模型 → 剪枝 → 微调 → 导出轻量模型」整合成一个 REST 任务接口（隶属于轻量化平台 *lighten* 的剪枝微服务）。
- **上游参考实现**：[https://github.com/ZJULearning/COP](https://github.com/ZJULearning/COP)

> 论文原始文档（算法说明、对比算法 NS/SFP/PFA/NRE/PFGM 与 VGG/ResNet/MobileNet 上的结果图）见 [`docs/README.md`](docs/README.md)。

---

## 目录结构与文件详解

当前文件夹体积约 **14 MB**（不含训练数据集与训练日志；数据集与日志为运行期产物，可按需下载 / 重新生成，见下文）。

```
Prune_classify_v2/
├── run.py                  # 【入口】Flask 服务，监听 0.0.0.0:8086（硬编码，见下）
├── pruning.py              # 【核心】Pruner 类：继承 Server.Algorithms.Algorithm，封装 train+auto_prune 为一个服务任务
├── pruning.bak.py          # 旧版 Pruner 实现备份（含 get_compression_info/parse_log 等完整逻辑），已弃用
├── config.py               # Flask app 实例 + 平台回调地址（内网 192.168.30.13:12885）+ SERVICE_PORT(未生效)
├── prune_cfg.cfg           # 示例配置文件（resnet32 + cifar10；字段说明见下文）
├── README.md               # 本文件
│
├── model_utils/            # 训练与剪枝核心逻辑
│   ├── train.py            #   训练原始（heavy）模型入口
│   ├── auto_prune.py       #   剪枝 + 微调（light 模型）入口 —— 工程主逻辑
│   ├── train_common.py     #   训练公共流程（构建 graph/sess、loss、metric、评估）
│   └── config.py           #   超参与「网络×数据集」注册表（get_train_args / parse_net_and_dataset）
├── networks/               # 网络定义
│   ├── net_base.py         #   NetBase 抽象基类（ABC）
│   ├── classification_base.py  # ClassificationBase：各分类网络基类（get_weights/restore/loss/metric）
│   ├── vgg11.py  vgg16.py
│   ├── resnet18.py  resnet32.py
│   └── mobilenet_for_cifar.py  mobilenet_for_imagenet.py
├── prune_algorithm/        # 各网络的剪枝实现（继承 PruneBase）
│   ├── prune_base.py       #   PruneBase：重要性计算 / 裁剪 / 权重迁移通用逻辑
│   ├── prune_common.py     #   公共工具（相关性/余弦/内积度量、归一化）
│   ├── prune_vgg11.py  prune_vgg16.py
│   ├── prune_resnet18.py  prune_resnet32.py
│   └── prune_mobilenet_for_cifar.py  prune_mobilenet_for_imagenet.py
│
├── datasets/               # 数据管线（返回 tf.data.Dataset）
│   ├── cifar10.py  cifar100.py  imagenet.py
│   └── (各 __pycache__/)
│
├── Server/                 # 服务基础设施
│   ├── Algorithms.py       #   Algorithm 抽象类 + TaskStates 枚举（NONE/INITIAL/RUNNING/FINISH/ABORT/ERROR）
│   ├── utils.py            #   make_folder / get_folder_size
│   └── getServerIP.py      #   get_host_ip()：自动获取本机内网 IP
│
├── docs/                   # 原始论文文档 + 示例脚本
│   ├── README.md           #   COP 论文说明
│   ├── readme.txt          #   训练/剪枝/ckpt→pb 简要命令 + 上游 GitHub 链接
│   ├── train.sh  prune.sh  #   各网络×数据集的推荐训练 / 剪枝命令
│   └── 日志解析方法.txt     #   parse_log 返回格式说明（array[n,5]: step epoch loss accuracy task_progress）
├── extra/                  # ImageNet 相关辅助
│   ├── imagenet_to_gcs.py  #   ImageNet → TFRecord 转换
│   ├── labels.txt          #   ImageNet 标签
│   ├── dlimgnet.sh         #   下载/处理 ImageNet 脚本
│   └── README.md
│
├── cache/                  # 服务运行时上传缓存（user.cfg / model.pth）
│   └── user.cfg            #   一份示例上传配置（network=vgg16）
├── Tasks/                  # 服务运行时生成的任务目录（当前为空，运行后写入 heavy_model/light_model/日志）
├── resnet32-cifar10-model/ # 一个示例（已训练 + 已剪枝）模型产物
│   ├── checkpoint + model.ckpt-10001.*   # 原始（heavy）模型
│   └── prune0.10/                       # 剪枝 + 微调（light）模型
│       ├── checkpoint + model.ckpt-8001.*
│       ├── model.pb           # 冻结推理图（约 1.6 MB）
│       ├── ckpt_to_pb.py / print_node.py / node_pb_structure.py  # ckpt→pb 与节点查看工具
│       ├── result.txt         # 训练/剪枝结果记录
│       └── readme.txt
│
└── .idea/                  # PyCharm 项目配置（IDE 自动生成，可删）
    └── (inspectionProfiles/ 等)
```

---

## 两种使用方式

1. **命令行独立运行**（`train.py` + `auto_prune.py`）——适合本地实验，不依赖外部平台。
2. **Flask 服务调用**（`run.py`）——适合作为轻量化平台的一个剪枝微服务，通过 HTTP 上传配置/模型、创建并启动任务、查询压缩结果。

---

## 环境要求

- Python 3.x
- **TensorFlow 1.x**（代码依赖 `tf.contrib.slim`、`tf.contrib.layers`、`tf.app.flags` 等 TF1 专有 API，**无法在 TF2 直接运行**；建议 TensorFlow ≥ 1.10.0，NumPy ≥ 1.14.1）
- 服务方式额外需要：`flask`、`flask-cors`
- 推荐在 CUDA 环境运行（`CUDA_VISIBLE_DEVICES` 控制 GPU 卡号）

---

## 支持的模型与数据集

| 网络                 | CIFAR10 | CIFAR100 | ImageNet |
| -------------------- | :-----: | :------: | :------: |
| VGG11                |   —   |    —    |    ✓    |
| VGG16                |   ✓   |    ✓    |    —    |
| ResNet18             |   —   |    —    |    ✓    |
| ResNet32             |   ✓   |    ✓    |    —    |
| MobileNet (cifar)    |   ✓   |    ✓    |    —    |
| MobileNet (imagenet) |   —   |    —    |    ✓    |

> 上表为**代码支持的模型 × 数据集组合**（由 `networks/`、`datasets/` 与 `model_utils/config.py` 注册决定）。**当前仓库不含任何数据集文件**——训练/重训前需自行准备数据并放到对应目录（见下）。

数据集读取在 `datasets/` 下实现，返回 `tf.data.Dataset`，默认读取路径：

- **CIFAR-10**：`data/cifar-10-batches-bin/*.bin`
- **CIFAR-100**：`data/cifar-100-binary/*.bin`
- **ImageNet**：需先转为 TFRecord，见 `extra/imagenet_to_gcs.py` 与 `extra/README.md`

### 数据集准备（以 CIFAR-10 为例）

训练需要官方二进制数据集，自行下载并放置到 `data/cifar-10-batches-bin/`：

1. 官网下载（官方二进制包，约 163 MB）：
   - 首页：[https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
   - 直链：[https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz)
2. 解压到 `data/` 目录（解压后自动生成 `cifar-10-batches-bin/`）：
   ```bash
   mkdir -p data && cd data
   wget https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
   tar -xzf cifar-10-binary.tar.gz
   # 得到 data/cifar-10-batches-bin/，内含 data_batch_1..5.bin、test_batch.bin 等 6 个 .bin
   ```
3. 验证：`datasets/cifar10.py` 会按 `data_dir + /cifar-10-batches-bin` 读取，无需额外处理。

> 注：CIFAR-100 同样在官网提供（`cifar-100-binary.tar.gz`）；ImageNet 需自行从官方申请并先用 `extra/imagenet_to_gcs.py` 转为 TFRecord。

---

## 配置文件（prune_cfg.cfg）

```ini
[model]
data_dir = ./data
dataset   = cifar10        # cifar10 / cifar100 / imagenet
network   = resnet32       # vgg11 / vgg16 / resnet18 / resnet32 / mobilenet_for_cifar / mobilenet_for_imagenet

[prune_para]
impt_method          = correlation   # 重要性度量: correlation / cosine / inner_product
normalize_method     = max           # 归一化: max / l1 / l2
conv_dense_separate = False          # 是否分别裁剪 conv 与 dense 层
merge_all            = False         # 残差网络: 是否在同一 block 内合并重要性
top_k                = 3
weight_decay_growing = False         # 微调时是否使用更大的 weight_decay
alpha = 1.0   # 相关性(correlation) 权重
beta  = 0.0   # 计算量(computational cost) 权重
gamma = 3.0   # 参数量(parameters) 权重
prune_rate = 0.1   # 全局裁剪比例（被剪掉的滤波器占比）
```

> `model_utils/config.py` 中 `get_train_args()` 按 `network + dataset` 自动给出学习率、batch size、epoch、各类数据增强等超参；新增网络时在此追加。

---

## 方式一：命令行独立运行

**1. 训练原始（heavy）模型**

```bash
python model_utils/train.py --train_dir=resnet32-cifar10-model \
    --dataset=cifar10 --data_dir=./data --network=resnet32
```

多网络/多数据集的完整命令见 [`docs/train.sh`](docs/train.sh)。

**2. 剪枝并微调（light 模型）**

```bash
python model_utils/auto_prune.py --train_dir=resnet32-cifar10-model \
    --dataset=cifar10 --data_dir=./data \
    --network=resnet32 --alpha=1.0 --beta=0.0 --gamma=3.0 --prune_rate=0.1
```

完整命令见 [`docs/prune.sh`](docs/prune.sh)（含 VGG / ResNet / MobileNet 在各数据集上的推荐 `prune_rate` 与 `alpha/beta/gamma`）。

**典型流程**（`auto_prune.train` 内部）：

1. 从 `Tasks/<proj>/heavy_model`（服务方式）或 `train_dir`（命令行）读取原始权重；
2. 用对应 `PruneAlg`（如 `PruneResNet32`）按 `alpha/beta/gamma` 计算滤波器重要性、确定各层待裁剪通道；
3. 构造通道数减少的新网络，迁移权重；
4. 微调（finetune）得到 `light_model`；
5. 评估并对比 heavy / light 的参数量、模型体积与精度。

示例产物见 `resnet32-cifar10-model/prune0.10/`：剪枝后 checkpoint 与 `model.pb`（冻结推理图，约 1.6 MB）。

---

## 方式二：Flask 服务

```bash
python run.py
```

服务监听 `0.0.0.0:8086`（见 `run.py` 末尾 `app.run(host=get_host_ip(), port='8086')`；`config.py` 里的 `SERVICE_PORT='12482'` 为备用变量，当前**未生效**）。启动后会向外部轻量化平台（地址见 `config.py` 的 `dest_url` / `add_task_url` / `update_task_url` / `query_task_url`）回传任务状态与压缩指标。

### HTTP 接口（前缀 `/increment`）

| 方法     | 路径                                  | 说明                                                             |
| -------- | ------------------------------------- | ---------------------------------------------------------------- |
| POST     | `/increment/upload_cfg/`            | 上传剪枝配置到`cache/user.cfg`，并触发 `pruner.upload_cfg()` |
| POST     | `/increment/upload_model/`          | 上传预训练模型到`cache/model.pth`                              |
| POST     | `/increment/create_task/`           | 创建任务并向平台登记（`add_model_to_db`）                      |
| POST     | `/increment/start_task`             | 启动剪枝任务（构造`Pruner` 并调用 `prune()`）                |
| GET      | `/increment/get_task_info?task_id=` | 查询任务状态与压缩指标（heavy/light 参数量、体积、精度）         |
| POST     | `/increment/check_task_name/`       | 检查任务名是否已存在                                             |
| GET/POST | `/increment/`                       | 任务首页 / 触发或查询剪枝                                        |
| GET      | `/`                                 | 健康检查，返回`<h1> lighten_classify_prune </h1>`              |

### 运行时产物

每次任务写入 `Tasks/<task_id>_<name>/`（当前 `Tasks/` 为空目录，运行后生成）：

```
Tasks/<task>/
├── heavy_model/        # 原始模型 + 训练日志 / 事件
├── light_model/        # 剪枝 + 微调后的模型 + <task>_log.txt（后接训练日志）
├── prune_cfg.cfg       # 本次任务配置（拷贝自上传或默认）
├── pretrained_model.pth
└── <task>_log.txt
```

> **部署注意**：`config.py` 中的回调地址（如 `192.168.30.13:12885`）为内网平台地址，需替换为实际环境；否则任务状态/指标无法回传（不影响本地剪枝计算本身）。

---

## 已有示例产物

`resnet32-cifar10-model/` 包含一个完整示例，分两层：

- **顶层 = 原始（heavy）模型**：`model.ckpt-10001.*`（约 6.2 MB）+ `checkpoint`
- **`prune0.10/` = 剪枝 + 微调（light）模型**：
  - `model.ckpt-8001.*`（约 5.3 MB）
  - `model.pb`（1.6 MB，冻结推理图）
  - `ckpt_to_pb.py` / `print_node.py` / `node_pb_structure.py`（ckpt → pb 转换与节点查看工具；注意 `readme.txt` 指出生成的 pb 尚未验证可用性，且转换需指定 `output_node` 名称）
  - `result.txt`（训练/剪枝结果记录）

---

## 扩展：接入自己的模型 / 数据集

- **新数据集**：在 `datasets/` 下新建 `new_dataset.py`，实现 `train_input_fn(data_dir, batch_size, epochs, **kargs)` 与 `test_input_fn(data_dir, batch_size, **kargs)`，返回 `tf.data.Dataset`，再在 `model_utils/config.py` 的 `parse_net_and_dataset` 中登记。
- **新模型**：在 `networks/` 下继承 `ClassificationBase` 实现网络，在 `prune_algorithm/` 下继承 `PruneBase` 实现其剪枝细节，最后在 `model_utils/config.py` 中登记。参考实现见 `networks/vgg16.py` 与 `prune_algorithm/prune_vgg16.py`。

---

## 引用

```bibtex
@inproceedings{wang2019cop,
  title={COP: Customized Deep Model Compression via Regularized Correlation-Based Filter-Level Pruning},
  author={Wang, Wenxiao and Fu, Cong and Guo, Jishun and Cai, Deng and He, Xiaofei},
  booktitle={International Joint Conference on Artificial Intelligence},
  year={2019}
}
```
