# -*- coding: utf-8 -*-
# @Time : 2020/7/12 18:40
# @Author : xutao
# @File : Algorithms.py
# @Project : Interface
import os
from abc import abstractclassmethod, ABCMeta


class Algorithm(metaclass=ABCMeta):
    def __init__(self, proj_name: str, cfg_path=None):
        self.cfg_path = cfg_path
        self.proj_name = proj_name
        #self.log_file = os.path.join('./output', self.proj_name, 'train/log.txt')
        self.log_file = os.path.join("./Tasks", self.proj_name, "light_model", self.proj_name + "_log.txt")
        self.tensorboard_dir = os.path.join('./output', self.proj_name, 'train')

    @abstractclassmethod
    def train(self):
        pass

    @abstractclassmethod
    def test(self):
        pass

    @abstractclassmethod
    def quantize(self):
        pass

    @abstractclassmethod
    def prune(self):
        pass

    @abstractclassmethod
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
