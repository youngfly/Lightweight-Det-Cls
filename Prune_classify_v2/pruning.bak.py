# -*- coding: utf-8 -*-
# @Time : 2020/7/14 10:20
# @Author : xutao
# @File : demo.py
# @Project : Interface

# change log
# 2020-07-16 xutao
# Add compression_info in get_model_info()
# Add get_compression_info()

# chang log
# 2020-07-28 xutao
# reformat the whole project

import os
import shutil
import threading
import configparser

from model_utils import auto_prune, train
from Server.utils import get_folder_size
from Server.Algorithms import Algorithm, TaskStates


class Pruner(Algorithm):
    def __init__(self, proj_name, cfg_path='prune_cfg.cfg'):
        super(Pruner, self).__init__(proj_name, cfg_path)
        self.task_thrd = None
        self.task_state = TaskStates.NONE

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)

    def train(self):
        # TODO: modify the target as your train_model function
        self.task_thrd = threading.Thread(target=self.train_model)
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()

    def prune(self):
        # TODO: modify the target as your quantize_model function
        self.task_thrd = threading.Thread(target=self.prune_model)
        self.task_state = TaskStates.INITIAL
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        self.task_state = TaskStates.RUNNING

    def stop(self):
        try:
            if self.task_thrd.is_alive():
                self.task_thrd.join()  # TODO: 取消参数0，实现子线程完成再进行主线程
                self.task_state = TaskStates.ABORT
            return True
        except NameError:
            return True
        except threading.ThreadError:
            return False

    def train_model(self):
        model_loss, self.heavy_model_accuracy, self.heavy_model_size = train.train(self.task_name, self.cfg_path)

    def prune_model(self):
        self.task_state = TaskStates.RUNNING
        print("Start training heavy model.")
        self.train_model()
        print("Finish training heavy model")
        print("Start pruning and testing light model.")
        prune_model_loss, self.light_model_accuracy, self.light_model_size = auto_prune.train(self.task_name,
                                                                                              self.cfg_path)
        print("Finish pruning and testing light model.")
        self.task_state = TaskStates.FINISH

    def get_thread_state(self):
        return self.task_state

    def get_model_info(self):

        flag = self.task_state == TaskStates.FINISH

        cf = configparser.ConfigParser()
        cf.read(self.cfg_path)

        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][1],
            'type': ['Classification', 'Detection'][0],
            'task_state': self.get_thread_state(),
            'task_info': self.parse_log() if self.task_state == TaskStates.RUNNING else 'none',
            'task_name': self.proj_name,
            'model_name': cf.get('model', 'network'),
            'compression_info': self.get_compression_info() if flag else 'none',
        }
        return model_info

    def get_compression_info(self):

        compres_info = {
            # if the num of parameter is difficult to acquire, JUST set it as the model_size(MB).
            'heavy_model_parameter': float(self.heavy_model_size),  # num of params in the original heavy model.
            'light_model_parameter': float(self.light_model_size),  # num of params in the new slim model.

            'heavy_model_size': float(self.heavy_model_size),
            # MB of the .pth/.pb/.ckpt file    in the storage space, such as 224 MB.
            'light_model_size': float(self.light_model_size),
            # MB of the .pth/.pb/.ckpt/.tflite in the storage space, such as 18 MB.

            # accuracy for classification, mAP for object detection.
            'heavy_model_accuracy': float(self.heavy_model_accuracy),  # accuracy of the original heavy model.
            'light_model_accuracy': float(self.light_model_accuracy),  # accuracy of the new slim model.

            # 'test_img_size': self.test_images.shape,  # the size of images to test your model fps in the test_model function.
            # 'heavy_model_fps': 15,  # fps speed of the original heavy model.
            # 'light_model_fps': 40,  # fps speed of the new slim model.
        }
        return compres_info

    def parse_log(self):

        if not os.path.exists(self.log_file):
            # print(self.log_file, 'does not exists.')
            return 'none'

        task_info = [["step", "loss", "regularization_loss", "train_acc"]]
        with open(self.log_file) as log_f:
            for lines in log_f.readlines():
                prune_train_info = lines.split()
                task_info.append(prune_train_info)
        log_f.close()

        return task_info
