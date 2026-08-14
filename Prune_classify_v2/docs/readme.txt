在数据集CIFAR-10上运行resnet32，生成训练模型，CIFAR-10为cifar-10-binary版本
python train.py --train_dir="resnet32-cifar10-model" --dataset="cifar10" --data_dir="./data" --network="resnet32"

对resnet32进行剪枝，剪枝生成的模型在对应模型文件夹下的prune0.10目录下
python auto_prune.py --train_dir=$train_dir --dataset="cifar10" --data_dir="./data" --network="resnet32" --alpha=1.0 --beta=0.0 --gamma=3.0 --prune_rate=0.1

剪枝后ckpt转pb在prune0.10下
ckpt_to_pb是将ckpt转为pb，但是没有测试生成的pb是否可用，而且转换时需要知道对应的output_node的名称


https://github.com/ZJULearning/COP
