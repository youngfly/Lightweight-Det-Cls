# UAV - 无人机车辆检测代码

- 使用整图影像的策略进行训练；
- TX2上检测速度为百毫秒级别；

# run:
0.待挂载的目录，组织方式如下：


/mnt/ExtraDisk/tf_workspace_dir/：
								
                                 code_dir:
                                 
                                            UAV_detect_main.py
                                            Config.py
                                            UserConfig.txt
                                            logic: .........

1.配置docker：

sudo nvidia-docker run -d -p 14000:22 -p 14001:6006 -p 14002:8888  --name ssd_lite
        -v /mnt/ExtraDisk/tf_workspace_dir/:/workspace ssd_docker:v0.1  /usr/sbin/sshd -D


2.run:

python3 UAV_detect_main.py /workspace/IMG123.xml

输出带有标签可视化的图片到输出路径:

python3 UAV_detect_main.py /workspace/IMG123.xml True     

