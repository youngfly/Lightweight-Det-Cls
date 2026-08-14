# -*- coding: utf-8 -*-
# @Time : 2020/7/12 18:40
# @Author : xutao
# @File : Algorithms.py
# @Project : Interface
import os
import shutil
from abc import abstractclassmethod, ABCMeta


class _TaskStates(object):
    def __init__(self):
        self.NONE = 'none'
        self.INITIAL = 'initial'

        self.RUNNING = 'running'
        self.FINISH = 'finish'

        self.ABORT = 'abort'
        self.ERROR = 'error'


class Algorithm(metaclass=ABCMeta):
    def __init__(self, proj_name: str, cfg_path='prune_cfg.cfg', task_id=-1):
        self.proj_name = proj_name
        #self.task_name = str(abs(hash(proj_name)))
        self.task_name = '{}_{}'.format(task_id, proj_name)
        self.task_id = task_id
        self.task_info = ''
        self.task_folder = os.path.join('Tasks', self.task_name)
        os.makedirs(self.task_folder, exist_ok=True)

        self.light_model_path = os.path.join(self.task_folder, 'light_model')
        os.makedirs(self.light_model_path, exist_ok=True)

        self.light_model_path = os.path.join(self.light_model_path,
                                             '{}.tflite'.format(self.task_name))

        self.heavy_model_path = os.path.join(self.task_folder, 'heavy_model')
        os.makedirs(self.heavy_model_path, exist_ok=True)

        self.heavy_model_size = 0
        self.light_model_size = 0

        self.heavy_model_accuracy = 0
        self.light_model_accuracy = 0

        self.heavy_model_param = 0
        self.light_model_param = 0

        self.cfg_path = os.path.join(self.task_folder, 'prune_cfg.cfg')
        shutil.copy(cfg_path, self.cfg_path)
        if os.path.exists('cache/user.cfg'):
            shutil.move('cache/user.cfg', self.cfg_path)

        self.model_path = os.path.join(self.task_folder, 'pretrained_model.pth')
        if os.path.exists('cache/model.pth'):
            shutil.move('cache/model.pth', self.model_path)

        self.log_file = os.path.join(self.task_folder, 'light_model', '{}_log.txt'.format(self.task_name))
        self.tensorboard_dir = ''

    # @abstractclassmethod
    # def train(self):
    #     pass
    #
    # @abstractclassmethod
    # def test(self):
    #     pass

    # @abstractclassmethod
    def quantize(self):
        pass

    @abstractclassmethod
    def prune(self):
        pass

    # @abstractclassmethod
    def distillation(self):
        pass

    @abstractclassmethod
    def stop(self):
        pass

    @abstractclassmethod
    def get_model_info(self):
        pass

    @abstractclassmethod
    def parse_log(self):
        pass

    @abstractclassmethod
    def upload_cfg(cls):
        pass

    # @abstractclassmethod
    # def package(self):
    #     pass

    def update_parm(self, parm_dict):
        for k, v in parm_dict.items():
            self.__setattr__(k, v)


TaskStates = _TaskStates()
