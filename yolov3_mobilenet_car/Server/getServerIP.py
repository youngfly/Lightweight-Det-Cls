# -*- coding: utf-8 -*-
# @Time : 2020/7/28 10:46
# @Author : xutao
# @File : getServerIP.py
# @Project : Interface

import socket


def get_host_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    finally:
        s.close()

    return ip

# II = get_host_ip()
# print(II)
