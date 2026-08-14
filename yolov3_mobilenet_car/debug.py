import time
from pruning import Pruner
from pruning import copy_tree
from Server.utils import make_folder
import os
import sys
#reload(sys)
#sys.setdefaultencoding('utf-8')
os.environ['CUDA_VISIBLE_DEVICES'] = '1'


make_folder("Tasks")
make_folder('cache')
prune = Pruner('你好测试')

prune.prune()
#while prune.get_thread_state()!=TaskStates.FINISH:
#    time.sleep(1)
time.sleep(150)

p_info = prune.get_model_info()
print(p_info)
"""
prune = Pruner("task_name1")
copy_tree(prune)
"""