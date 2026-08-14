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
from multiprocessing import Manager, Process
import requests
import datetime
import json

from model_utils import auto_prune, train
from Server.utils import get_folder_size
from Server.Algorithms import Algorithm, TaskStates
from config import add_task_url, update_task_url


def add_model_to_db(proj_name, ):
    task_info = {
        'TaskTime': datetime.datetime.now(),
        'TaskName': proj_name,
        'TaskState': TaskStates.NONE,
        'TaskType': 'Increment',
        'ModelName': 'VGG',
        'ModelType': 'Classify',
    }

    try:
        result = requests.post(add_task_url, task_info)
        js_dict = json.loads(result.content)

        print('add task: ', js_dict)
        return js_dict
    except:
        print('add task error')
        return ''


def train_model(self, parm_dict):
    model_loss, self.heavy_model_accuracy, self.heavy_model_size = train.train(self.task_name, self.cfg_path)
    parm_dict['heavy_model_accuracy'] = self.heavy_model_accuracy
    parm_dict['heavy_model_size'] = self.heavy_model_size
    return parm_dict


def prune_model(self, parm_dict):
    self.update_task_state(state=TaskStates.RUNNING)

    try:
        print("Start training heavy model.")
        parm_dict = train_model(self, parm_dict)
        print("Finish training heavy model")
        print("Start pruning and testing light model.")
        prune_model_loss, self.light_model_accuracy, self.light_model_size = auto_prune.train(self.task_name,
                                                                                              self.cfg_path)
        print("Finish pruning and testing light model.")
        self.update_task_state(state=TaskStates.FINISH)

        parm_dict['light_model_accuracy'] = self.light_model_accuracy
        parm_dict['light_model_size'] = self.light_model_size
        parm_dict['task_state'] = self.task_state

        self.get_model_info()
        self.update_model_info()


    except:
        self.update_task_state(state=TaskStates.ERROR)


class Pruner(Algorithm):
    def __init__(self, proj_name, cfg_path='prune_cfg.cfg', task_id=0):
        super(Pruner, self).__init__(proj_name, cfg_path, task_id)
        self.task_thrd = None
        self.task_state = TaskStates.NONE
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)

    def update_model_info(self):
        task_info = {
            'TaskID': self.task_id,
            'TaskState': self.task_state,
            'TaskInfo': self.task_info,
            'ModelFolder': os.path.join(os.getcwd(), self.task_folder, 'light_model'),

            'HeavyModelParameter': float(self.heavy_model_size),
            'LightModelParameter': float(self.light_model_size),
            'HeavyModelSize': float(self.heavy_model_size),
            'LightModelSize': float(self.light_model_size),
            'HeavyModelAccuracy': float(self.heavy_model_accuracy),
            'LightModelAccuracy': float(self.light_model_accuracy),
        }
        try:
            result = requests.post(update_task_url, task_info)
            js_dict = json.loads(result.content)
            print('update task: ', js_dict)
        except:
            print('update task info error.')

    def update_task_state(self, state):
        self.task_state = state
        task_info = {
            'TaskID': self.task_id,
            'TaskState': self.task_state,
        }
        print(task_info)
        try:
            result = requests.post(update_task_url, task_info)
            js_dict = json.loads(result.content)
            print('update task state: ', js_dict)
        except:
            print('update task state error.')

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)
        self.cf.read(self.cfg_path)

    def upload_model(self):
        shutil.copy('cache/model.pth', self.model_path)

    def prune(self):
        # TODO: modify the target as your quantize_model function
        self.task_thrd = threading.Thread(target=self.slaver)
        #self.task_state = TaskStates.INITIAL
        self.update_task_state(state=TaskStates.INITIAL)
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        #self.task_state = TaskStates.RUNNING
        self.update_task_state(state=TaskStates.RUNNING)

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

    def slaver(self):
        #self.task_state = TaskStates.RUNNING
        self.update_task_state(state=TaskStates.RUNNING)
        parm_dict = Manager().dict()
        worker_thrd = Process(target=prune_model, args=(self, parm_dict))
        worker_thrd.daemon = False
        worker_thrd.start()
        worker_thrd.join()
        #self.task_state = TaskStates.FINISH
        self.update_task_state(state=TaskStates.FINISH)
        self.update_parm(dict(parm_dict))

    def get_thread_state(self):
        return self.task_state

    def get_model_info(self):
        flag = self.task_state == TaskStates.FINISH

        cf = configparser.ConfigParser()
        cf.read(self.cfg_path)
        self.network_name = cf.get('model', 'network')

        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][1],
            'type': ['Classification', 'Detection'][0],
            'task_state': self.get_thread_state(),
            'task_info': self.parse_log() if self.task_state == TaskStates.RUNNING else 'none',
            'task_name': self.proj_name,
            'task_type': 'Prune',
            'model_name': self.network_name,
            'model_type': ['Classification', 'Detection'][0],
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

        if not os.path.exists(self.log_file.replace('light', 'heavy')):
            return 'none'

        task_info = [["step", "model_name", "train_acc"]]

        with open(self.log_file.replace('light', 'heavy')) as log_f:
            for lines in log_f.readlines():
                step, _, _, train_acc = lines.split()
                task_info.append([step, self.network_name, train_acc])

        if not os.path.exists(self.log_file):
            return task_info

        with open(self.log_file) as log_f:
            for lines in log_f.readlines():
                step, _, _, train_acc = lines.split()
                task_info.append([step, 'Pruned {}'.format(self.network_name), train_acc])

        return task_info
