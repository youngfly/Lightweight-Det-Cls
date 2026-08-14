#!/usr/bin/env python
# 一次性上传脚本：把 distillation/weights/ 整目录上传到 ModelScope 模型仓库
# 用法（在 Bash 可用时执行）：
#   MS_TOKEN="ms-067d85d3-512c-4cfd-944d-f92fa48ae4d3" python _upload_weights_modelscope.py
import os
import sys
import time

from modelscope.hub.api import HubApi

TOKEN = os.environ.get("MS_TOKEN")
if not TOKEN:
    print("ERROR: 请先设置环境变量 MS_TOKEN")
    sys.exit(1)

REPO = "learnai2/distill-det-model"
FOLDER = r"C:\Users\admin\Desktop\lightweight\distillation\weights"

api = HubApi(token=TOKEN)

# 1) 验证仓库可访问 + token 写权限
try:
    files = api.list_repo_files(REPO, repo_type="model")
    print(f"[verify] repo={REPO} 可访问，远端已有文件数={len(files)}")
except Exception as e:
    print(f"[verify] 失败: {type(e).__name__}: {e}")
    sys.exit(1)

# 2) 统计待传文件
all_files = []
for root, _, fs in os.walk(FOLDER):
    for f in fs:
        all_files.append(os.path.join(root, f))
total_mb = sum(os.path.getsize(p) for p in all_files) / 1e6
print(f"[upload] 待传 {len(all_files)} 个文件，共 {total_mb:.1f} MB，来源: {FOLDER}")

# 3) 上传（weights 内内容为仓库根；repo_type=model 对应模型仓库）
t0 = time.time()
api.upload_folder(
    repo_id=REPO,
    folder_path=FOLDER,
    repo_type="model",
    token=TOKEN,
)
print(f"[upload] 完成，耗时 {time.time() - t0:.1f}s")
