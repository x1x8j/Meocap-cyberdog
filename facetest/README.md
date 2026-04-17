# 基于机器狗的人脸识别
推荐安装环境： Ubuntu 20.04 + ROS2 Galactic
仿真平台环境下载 https://github.com/MiRoboticsLab/cyberdog_sim
## 导入
将facetest目录导入cyberdog_sim-main目录中
## 运行
### 启动仿真平台
```bash
$ cd cyberdog_sim-main/
$ python3 src/cyberdog_simulator/cyberdog_gazebo/script/launchsim.py
```
### 运行人脸录入代码
运行前应先打开虚拟机的摄像头（在虚拟机/可移动设备中找到你电脑的摄像头并连接）
```bash
$ cd facetest/
$ python3 face_trainer.py
```
代码启动后显示：
人脸检测器加载成功
选择模式:
1.从目录训练模型
2.捕获新的人脸样本

请输入选择 (1 或 2): 
这时输入2录入人脸
显示
请输入人物姓名: 
这时输入你的名字
显示
请输入要捕获的样本数量 (默认20): 
这时输入一个数比如30
人脸录入完成后可以在facetest目录中的faces文件夹下找到你录入的人脸
### 运行人脸识别代码
在facetest目录中的known_faces目录下加入你自己或其他人的人脸jpg格式照片并命名，这里加入为张三.jpg，李四.jpg
将facetest目录中的facetest.py代码中的318，332行的person1改成张三，320，334行的person2改成李四。
开启机器狗摄像头，新打开一个终端窗口，运行，
```bash
$ ros2 run image_tools cam2image
```
若想可视化摄像头拍摄的内容，再新打开一个终端窗口，运行，
```bash
$ rqt
```
回到之前的终端窗口运行，
```bash
$ python3 facetest.py
```
显示：

初始化机器人控制系统...
初始化ROS2节点...
[INFO] [1758180661.481548606] [face_recognition_node]: 已加载: 张三
[INFO] [1758180662.945306607] [face_recognition_node]: 已加载: 李四
系统初始化中...
已知人脸: ['张三', '李四']
执行站立动作...
✓ 机器人已成功站立
开始持续人脸识别循环...
按 Ctrl+C 停止程序
识别到: 张三 (置信度: 0.61), 执行对应动作
未检测到有效人脸，恢复站立
执行站立动作...
识别到: 张三 (置信度: 0.61), 执行对应动作

键入Ctrl+C 停止程序