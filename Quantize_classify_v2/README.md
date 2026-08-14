# Quantize_classify_v2

图像分类模型的 **量化（Quantization）服务**：把 Keras / TensorFlow `SavedModel` 转换为 TFLite 量化模型，并对比量化前后的体积与精度。

底层使用 `tf.lite.TFLiteConverter` 先做浮点转换、再做量化转换，对外提供基于 Flask 的 REST 接口，支持上传模型/配置、创建并启动量化任务、查询任务状态与压缩信息。

---

## 目录结构（当前仓库实际内容）

```
Quantize_classify_v2/
├── run.py                 # Flask 服务入口，暴露量化任务的 REST 接口
├── quantization.py        # Quantizer 类（继承 Algorithm），编排一次量化任务
├── quantization.bak.py     # ⚠️ 历史遗留：2020-07-28 重构前的旧备份，已被 quantization.py 取代，可删
├── config.py              # Flask app 实例 + 后端服务地址
├── quantize_cfg.cfg       # 默认配置文件（模型选择、是否 finetune、训练参数）
│
├── model_code/            # 量化核心逻辑
│   ├── model.py           # load_model / dataset / build_model（finetune + 保存）
│   ├── model_test.py      # heavy_model_test / light_model_test（TFLite 推理测精度）
│   ├── quantize_model.py  # quantize_model()：SavedModel → float + 量化 TFLite
│   ├── pre_model.py       # 生成预训练 SavedModel（运行后才会产生 Model/ 目录）
│   └── readme.txt         # 模块说明（作者原注）
│
├── Server/                # 任务框架与工具
│   ├── Algorithms.py      # Algorithm 抽象基类 + TaskStates 状态机
│   ├── utils.py           # make_folder / get_folder_size
│   └── getServerIP.py     # get_host_ip()：获取本机内网 IP
│
├── cache/                 # 运行时上传产物目录（run.py 启动时自动创建）
│   ├── user.cfg           # 通过接口上传的配置文件
│   └── model.pth          # ⚠️ 历史遗留孤立文件，没有任何代码引用，可删
│
├── Tasks/                 # 运行时任务输出目录（首次启动自动创建，当前为空）
│
├── .idea/                 # ⚠️ PyCharm 工程元数据，非项目运行所需，建议加入 .gitignore
└── */__pycache__/         # ⚠️ Python 编译缓存，运行自动生成，建议加入 .gitignore
```

> **关于 `Model/`**：本仓库当前**不包含**预训练权重目录。运行量化前必须先执行
> `python model_code/pre_model.py` 生成 `Model/<name>/`（见下方「准备预训练模型」）。

---

## 环境依赖

| 依赖 | 用途 |
|------|------|
| `tensorflow`（含 `keras`） | 模型加载、finetune、TFLite 转换与推理 |
| `flask` / `flask_cors` | 提供 REST 服务 |
| `requests` | 向编排后端上报任务状态/模型信息 |
| `numpy` | 推理前处理 |
| `configparser` | 读取 `.cfg` 配置（Python 标准库） |

```bash
pip install tensorflow flask flask-cors requests numpy
```

> 代码基于较早期的 TensorFlow 2.x（Keras 顺序/函数式 API）与 Python 3.6 编写，
> 在高版本 TF 上可能需要微调（如 `tf.lite.TFLiteConverter` 的导入方式）。

---

## 配置说明（`quantize_cfg.cfg`）

```ini
[Model]
own_model = False     # True: 用户自行上传 Keras 模型；False: 使用 Model/ 下的预训练模型
model = resnet18      # own_model=False 时可选: resnet18/resnet50/resnet101/resnet152/vgg16/vgg19
finetune = False      # True: 在数据集上 finetune 后再量化；False: 直接量化

[Train]
dataset = cifar10     # finetune / 测试所用数据集: cifar10 / mnist
epoch = 2             # finetune 轮数
batchsize = 4         # finetune batch size
```

通过接口上传的 `user.cfg` 会覆盖上述默认配置。

---

## 使用流程

### 1. 准备预训练模型（仓库当前不含，必须先生成）

仓库目前没有 `Model/` 目录。量化任务默认从 `Model/<model>` 读取 base 模型，
因此需要先生成权重：

```bash
# 生成 Model/resnet18、resnet50、resnet101、vgg16（写入 Model/<name>/，SavedModel 格式）
python model_code/pre_model.py
```

脚本行为（`model_code/pre_model.py` 末尾 `name_list`）：

| 模型 | 生成方式 | 是否需要联网 |
|------|----------|--------------|
| `resnet18`  | 从零构建（CIFAR-10 结构，随机初始化） | 否 |
| `resnet50`  | Keras 应用，下载 ImageNet 权重 | 是 |
| `resnet101` | Keras 应用，下载 ImageNet 权重 | 是 |
| `vgg16`     | Keras 应用，下载 ImageNet 权重 | 是 |

> `resnet152` / `vgg19` 在脚本中已注释，取消注释可一并生成。
> 脚本默认 `input_shape=(32,32,3)`、`num_classes=10`（适配 CIFAR-10）；
> 若要用于其他数据集需同步修改脚本与配置。
>
> 若改为 `own_model = True`，则可跳过此步、改为通过接口上传自己的 Keras 模型。

### 2. 启动量化服务

```bash
python run.py
```

服务监听本机内网 IP 的 **8086** 端口（由 `run.py` 中 `app.run(port='8086')` 指定，
`config.py` 中的 `SERVICE_PORT` 仅用于后端编排，不影响本地监听端口）。

---

## 接口说明（REST）

| 方法     | 路径                                  | 说明                                                            |
| -------- | ------------------------------------- | --------------------------------------------------------------- |
| POST     | `/increment/upload_cfg/`            | 上传配置文件 →`cache/user.cfg`                               |
| POST     | `/increment/upload_model/`          | 上传模型 zip →`cache/model.zip`（解压到任务目录 `model/`） |
| POST     | `/increment/create_task/`           | 创建任务（向后端登记）                                          |
| POST     | `/increment/start_task/`            | 启动量化，参数`TaskID`、`TaskName`                          |
| GET      | `/increment/get_task_info?task_id=` | 查询任务状态与压缩信息（体积/精度对比）                         |
| POST     | `/increment/check_task_name/`       | 检查任务名是否已存在                                            |
| GET/POST | `/increment/`                       | 首页：触发量化 / 获取模型信息                                   |
| GET      | `/`                                 | 健康检查，返回`lighten_classify_quantize`                     |

### 量化流程（`Quantizer`）

1. 根据 `own_model` 决定模型来源：用户上传 或 `Model/<model>`（缺失时回退到 `Model/`）。
2. 根据 `finetune` 决定：finetune 后保存，或直接拷贝为 `heavy_model`。
3. `quantize_model()` 用 `TFLiteConverter` 先产浮点、再产量化模型，输出到
   `Tasks/<task_id>_<name>/light_model/<task>.tflite`。
4. `test_model()` 在 cifar10 上分别测试 `heavy_model` 与量化后 `light_model` 的精度。
5. 任务结束后通过 HTTP 回调（`update_task_url` 等）把压缩信息上报后端
   （后端不可达时报错被捕获、不影响本地产物）。

---

## 任务产物

每次任务在 `Tasks/<task_id>_<name>/` 下生成：

```
Tasks/<task_id>_<name>/
├── heavy_model/        # 原始（未量化）模型
├── light_model/
│   └── <task>.tflite    # 量化后模型
├── model.zip           # 用户上传的模型（若通过接口上传）
└── quantize_cfg.cfg    # 本次任务使用的配置副本
```

返回的压缩信息（`compression_info`）包含：
`heavy/light_model_parameter`、`heavy/light_model_size`、`heavy/light_model_accuracy`。

---

## 注意事项

- **后端地址是硬编码的内部地址**：`config.py` 中的 `192.168.x.x` 为原编排后端，
  独立使用本服务做量化时这些回调会静默失败，不影响本地 `Tasks/` 产物的生成。
- **`Model/` 不随仓库提供**：必须先执行 `pre_model.py` 生成，否则量化会因找不到 base 模型而失败。
- **可清理的遗留文件**：`quantization.bak.py`（旧备份）、`cache/model.pth`（无引用孤立文件）、
  `.idea/`、`*/__pycache__/` 均可安全删除或加入 `.gitignore`，不影响功能。
- **CPU 推理测试**：`light_model_test` 逐张图用 TFLite interpreter 推理，
  数据集较大时耗时较长，属预期行为。
