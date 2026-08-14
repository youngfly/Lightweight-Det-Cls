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
import zipfile
import datetime
import json

from model_code.model import *
from model_code.model_test import heavy_model_test, light_model_test
from model_code.quantize_model import quantize_model
from Server.utils import get_folder_size
from Server.Algorithms import Algorithm, TaskStates
from config import dest_url
from config import add_task_url, update_task_url


def add_model_to_db(proj_name, ):
    task_info = {
        'TaskTime': datetime.datetime.now(),
        'TaskName': proj_name,
        'TaskState': TaskStates.NONE,
        'TaskType': 'Increment',
        'ModelName': 'resnet',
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





def quantize_model_f(self, parm_dict):
    self.update_task_state(state=TaskStates.RUNNING)
    # use a model from user
    if True:
        if self.cf.get('Model', 'own_model').lower() == 'true':
            print('Please upload your own keras model into "heavy_model" directory')

        # use a model from the system
        else:
            model_name = self.cf.get('Model', 'model')
            # pre_model = os.path.join('Model', model_name)
            pre_model = os.path.join(self.task_folder, 'model')
            if not os.path.exists(pre_model):
                pre_model = os.path.join('Model', model_name)

            if self.cf.get('Model', 'finetune').lower() == 'true':
                build_model(pre_model, self.heavy_model_path, self.cfg_path)
            else:
                print('load the model from:', pre_model)
                if os.path.exists(self.heavy_model_path):
                    # os.removedirs(self.heavy_model_path)
                    shutil.rmtree(self.heavy_model_path)
                shutil.copytree(pre_model, self.heavy_model_path)

        self.heavy_model_size, self.light_model_size = quantize_model(self.cfg_path, self.task_name)

        parm_dict['heavy_model_size'] = self.heavy_model_size
        parm_dict['light_model_size'] = self.light_model_size
        parm_dict['heavy_model_param'] = self.heavy_model_size / 32
        parm_dict['light_model_param'] = self.heavy_model_size / 32

        self.test_model(parm_dict)
        print(parm_dict)
        self.update_task_state(state=TaskStates.FINISH)

    # except:
    #     self.update_task_state(state=TaskStates.ERROR)
    # print('***************model_info*****************')
    # print(self.get_model_info())


class Quantizer(Algorithm):
    def __init__(self, proj_name, cfg_path='quantize_cfg.cfg', task_id=0):
        super(Quantizer, self).__init__(proj_name, cfg_path, task_id)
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

            'HeavyModelParameter': float(self.heavy_model_param),
            'LightModelParameter': float(self.light_model_param),
            'HeavyModelSize': float(self.heavy_model_size),
            'LightModelSize': float(self.light_model_size),
            'HeavyModelAccuracy': float(self.heavy_model_accuracy),
            'LightModelAccuracy': float(self.light_model_accuracy),
        }
        print(task_info)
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

    def add_model_to_db(self):

        model_info = {
            'task_name': self.proj_name,
            'model_name': 'RESNET18',
            'model_type': 'classify',
            'model_folder': os.path.join(os.getcwd(), self.task_folder, 'light_model'),
        }
        result = requests.post(dest_url, model_info)

        print('add model: ', result)

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)
        self.cf.read(self.cfg_path)

    def upload_model(self):
        shutil.copy('cache/model.zip', self.model_path)
        dst_dir = os.path.join(self.task_folder, 'model')
        z = zipfile.ZipFile(self.model_path, 'r')
        for file in z.namelist():
            z.extract(file, dst_dir)

    def quantize(self):
        self.task_thrd = threading.Thread(target=self.slaver)
        #self.task_state = TaskStates.INITIAL
        self.update_task_state(state=TaskStates.INITIAL)
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        #self.task_state = TaskStates.RUNNING
        self.update_task_state(state=TaskStates.RUNNING)

    def slaver(self):
        self.update_task_state(state=TaskStates.RUNNING)
        #self.task_state = TaskStates.RUNNING
        parm_dict = Manager().dict()
        worker_thrd = Process(target=quantize_model_f, args=(self, parm_dict))
        worker_thrd.daemon = False
        worker_thrd.start()
        worker_thrd.join()
        self.update_task_state(state=TaskStates.FINISH)
        #self.task_state = TaskStates.FINISH
        #self.add_model_to_db()
        self.update_parm(dict(parm_dict))
        self.get_model_info()
        self.update_model_info()


    def test_model(self, parm_dict):
        # prepare dataset
        # self.heavy_model_size = get_folder_size(self.heavy_model_path) / 1024
        # self.light_model_size = os.path.getsize(self.light_model_path) / 1024

        print("Start testing model.")
        cifar10 = keras.datasets.cifar10
        (train_images, train_labels), (test_images, test_labels) = cifar10.load_data()
        test_images = test_images / 255.0
        # your own model_test
        self.heavy_model_accuracy = heavy_model_test(self.heavy_model_path, test_images, test_labels)
        self.light_model_accuracy = light_model_test(self.light_model_path, test_images, test_labels)
        print("Finish testing model.")
        self.task_state = TaskStates.FINISH

        parm_dict['heavy_model_accuracy'] = self.heavy_model_accuracy
        parm_dict['light_model_accuracy'] = self.light_model_accuracy
        parm_dict['task_state'] = self.task_state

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
            'task_type': 'Quantize',
            #'model_name':'resnet',
            'model_type':['Classification','Detection'][0],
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
