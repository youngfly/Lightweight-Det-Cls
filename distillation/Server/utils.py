# -*- coding: utf-8 -*-
# @Time : 2020/7/28 18:32
# @Author : xutao
# @File : utils.py
# @Project : Interface

import os


def make_folder(folder_path):
    if os.path.exists(folder_path):
        return

    os.makedirs(folder_path)


def get_folder_size(dst_folder):
    size = 0
    for root, dirs, files in os.walk(dst_folder):
        size += sum([os.path.getsize((os.path.join(root, name))) for name in files])
    return size
