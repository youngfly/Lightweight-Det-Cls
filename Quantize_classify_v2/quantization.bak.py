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

from model_code.model import *
from model_code.model_test import heavy_model_test, light_model_test
from model_code.quantize_model import quantize_model
from Server.utils import get_folder_size
from Server.Algorithms import Algorithm, TaskStates


class Quantizer(Algorithm):
    def __init__(self, proj_name, cfg_path='quantize_cfg.cfg'):
        super(Quantizer, self).__init__(proj_name, cfg_path)
        self.task_thrd = None
        self.task_state = TaskStates.NONE
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)
        self.cf.read(self.cfg_path)

    def test(self):
        # TODO: modify the target as your test_model function
        self.task_thrd = threading.Thread(target=self.test_model)
        self.task_state = TaskStates.INITIAL
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        self.task_state = TaskStates.RUNNING

    def quantize(self):
        # TODO: modify the target as your quantize_model function
        self.task_thrd = threading.Thread(target=self.quantize_model)
        # self.task_thrd = multiprocessing.Process(target=self.quantize_model)
        self.task_state = TaskStates.INITIAL
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        # self.task_thrd.daemon = True
        self.task_thrd.start()
        self.task_state = TaskStates.RUNNING

    def test_model(self):
        # prepare dataset
        self.task_state = TaskStates.RUNNING

        self.heavy_model_size = get_folder_size(self.heavy_model_path) / 1024
        self.light_model_size = os.path.getsize(self.light_model_path) / 1024

        print("Start testing model.")
        cifar10 = keras.datasets.cifar10
        (train_images, train_labels), (test_images, test_labels) = cifar10.load_data()
        test_images = test_images / 255.0
        # your own model_test
        self.heavy_model_accuracy = heavy_model_test(self.heavy_model_path, test_images, test_labels)
        self.light_model_accuracy = light_model_test(self.light_model_path, test_images, test_labels)
        print("Finish testing model.")
        self.task_state = TaskStates.FINISH

    def quantize_model(self):
        # use a model from user
        if self.cf.get('Model', 'own_model').lower() == 'true':
            print('Please upload your own keras model into "heavy_model" directory')

        # use a model from the system
        else:
            model_name = self.cf.get('Model', 'model')
            pre_model = os.path.join('Model', model_name)

            if self.cf.get('Model', 'finetune').lower() == 'true':
                build_model(pre_model, self.heavy_model_path, self.cf)
            else:
                print('load the model.')
                if os.path.exists(self.heavy_model_path):
                    os.removedirs(self.heavy_model_path)
                shutil.copytree(pre_model, self.heavy_model_path)

        self.heavy_model_param, self.light_model_param = quantize_model(self.cfg_path, self.task_name)
        self.test_model()
        exit(0)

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

    def get_thread_state(self):
        return self.task_state

    def get_model_info(self):

        flag = self.task_state == TaskStates.FINISH

        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][2],
            'type': ['Classification', 'Detection'][0],
            'task_state': self.get_thread_state(),
            'task_info': 'none',
            'task_name': self.proj_name,
            'model_name': self.cf.get('Model', 'model'),
            'compression_info': self.get_compression_info() if flag else 'none',
        }
        return model_info

    def get_compression_info(self):

        # self.test_model()

        compres_info = {
            # if the num of parameter is difficult to acquire, JUST set it as the model_size(MB).
            'heavy_model_parameter': float(self.heavy_model_param / 1024),  # num of params in the original heavy model.
            'light_model_parameter': float(self.light_model_param / 1024),  # num of params in the new slim model.

            'heavy_model_size': float(self.heavy_model_size / 1024),
            # MB of the .pth/.pb/.ckpt file    in the storage space, such as 224 MB.
            'light_model_size': float(self.light_model_size / 1024),
            # MB of the .pth/.pb/.ckpt/.tflite in the storage space, such as 18 MB.

            # accuracy for classification, mAP for object detection.
            'heavy_model_accuracy': float(self.heavy_model_accuracy),  # accuracy of the original heavy model.
            'light_model_accuracy': float(self.light_model_accuracy),  # accuracy of the new slim model.

            # 'test_img_size': self.test_images.shape,  # the size of images to test your model fps in the test_model function.
            # 'heavy_model_fps': 15,  # fps speed of the original heavy model.
            # 'light_model_fps': 40,  # fps speed of the new slim model.
        }
        return compres_info
