# -*- coding: utf-8 -*-

import time
from distill import Distillator
from Server.utils import make_folder

make_folder('Tasks')
make_folder('cache')
dis = Distillator('你好测试')
#dis.train_model()
# dis.distill_model()
# dis.test_model()
#dis.test_re()
#dis.copy_tree()

dis.distillation()
time.sleep(2000)
#d_info = dis.get_model_info()
#print(d_info)

