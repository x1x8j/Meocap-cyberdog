# face_trainer.py
import os
import cv2
import numpy as np
import pickle
from pathlib import Path
import time

class FaceTrainer:
    def __init__(self):
        # 尝试不同的方式获取Haar级联分类器路径
        try:
            # 方法1: 使用cv2.data.haarcascades（新版本OpenCV）
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except AttributeError:
            try:
                # 方法2: 使用绝对路径（适用于大多数Linux系统）
                self.face_cascade = cv2.CascadeClassifier('/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml')
            except:
                try:
                    # 方法3: 使用其他可能路径
                    self.face_cascade = cv2.CascadeClassifier('/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml')
                except:
                    # 方法4: 如果以上都失败，尝试直接加载（在某些系统上可能有效）
                    self.face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
        
        # 检查是否成功加载了分类器
        if self.face_cascade.empty():
            print("警告: 未能加载人脸检测器，人脸检测功能将不可用")
        else:
            print("人脸检测器加载成功")
        
        # 人脸识别器
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # 存储人脸标签和名称的映射
        self.labels = {}
        self.current_id = 0
        
        # 训练数据目录
        self.training_data_dir = "faces"
        
        # 确保目录存在
        Path(self.training_data_dir).mkdir(exist_ok=True)
    
    def load_training_data(self):
        """加载已训练的人脸数据"""
        try:
            if os.path.exists('face_labels.pickle'):
                with open('face_labels.pickle', 'rb') as f:
                    self.labels = pickle.load(f)
                    # 更新当前ID
                    if self.labels:
                        self.current_id = max(self.labels.keys()) + 1
                print("已加载人脸标签数据")
            else:
                print("未找到人脸标签数据文件")
        except Exception as e:
            print(f"加载人脸标签数据时出错: {str(e)}")
        
        try:
            if os.path.exists('face_training.yml'):
                self.recognizer.read('face_training.yml')
                print("已加载人脸训练数据")
            else:
                print("未找到人脸训练数据文件")
        except Exception as e:
            print(f"加载人脸训练数据时出错: {str(e)}")
    
    def save_training_data(self):
        """保存训练数据"""
        try:
            with open('face_labels.pickle', 'wb') as f:
                pickle.dump(self.labels, f)
            self.recognizer.write('face_training.yml')
            print("已保存人脸训练数据")
        except Exception as e:
            print(f"保存人脸训练数据时出错: {str(e)}")
    
    def train_from_directory(self):
        """从目录中训练模型，目录结构应为: faces/person_name/image.jpg"""
        faces = []
        ids = []
        
        # 检查目录是否存在
        if not os.path.exists(self.training_data_dir):
            print(f"训练数据目录 {self.training_data_dir} 不存在")
            return
        
        # 遍历目录
        for root, dirs, files in os.walk(self.training_data_dir):
            for file in files:
                if file.endswith("png") or file.endswith("jpg") or file.endswith("jpeg"):
                    path = os.path.join(root, file)
                    label = os.path.basename(root).replace(" ", "-").lower()
                    
                    # 添加标签
                    if label not in self.labels.values():
                        self.labels[self.current_id] = label
                        label_id = self.current_id
                        self.current_id += 1
                    else:
                        # 找到现有的标签ID
                        label_id = [k for k, v in self.labels.items() if v == label][0]
                    
                    # 读取图像并检测人脸
                    img = cv2.imread(path)
                    if img is None:
                        print(f"无法读取图像: {path}")
                        continue
                        
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    
                    # 检测人脸
                    faces_rect = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(30, 30)
                    )
                    
                    if len(faces_rect) == 0:
                        print(f"在图像 {path} 中未检测到人脸")
                        continue
                    
                    for (x, y, w, h) in faces_rect:
                        faces.append(gray[y:y+h, x:x+w])
                        ids.append(label_id)
        
        if faces:
            # 训练模型
            self.recognizer.train(faces, np.array(ids))
            
            # 保存数据
            self.save_training_data()
            print(f"训练完成! 共训练 {len(set(ids))} 个人, {len(faces)} 张人脸图像")
        else:
            print("未找到有效的人脸图像进行训练")
    
    def capture_face_samples(self, name, num_samples=20):
        """从摄像头捕获人脸样本 - 简化版本，不使用OpenCV窗口"""
        # 创建人物目录
        person_dir = os.path.join(self.training_data_dir, name)
        Path(person_dir).mkdir(exist_ok=True)
        
        # 打开摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("无法打开摄像头")
            return
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print(f"开始捕获 {name} 的人脸样本，请面对摄像头...")
        print("程序将自动捕获样本，无需按键操作")
        print("捕获过程中请保持面部在摄像头前，并缓慢移动头部以获取不同角度")
        
        count = 0
        last_capture_time = 0
        capture_interval = 1.0  # 每秒捕获一次
        
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("无法读取摄像头帧")
                break
            
            # 转换为灰度图
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 检测人脸
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            current_time = time.time()
            
            # 如果检测到人脸且距离上次捕获时间超过间隔
            if len(faces) == 1 and (current_time - last_capture_time) > capture_interval:
                x, y, w, h = faces[0]
                
                # 保存人脸图像
                face_img = gray[y:y+h, x:x+w]
                # 调整图像大小以确保一致性
                face_img = cv2.resize(face_img, (200, 200))
                filename = os.path.join(person_dir, f"{name}_{count}.jpg")
                cv2.imwrite(filename, face_img)
                count += 1
                last_capture_time = current_time
                print(f"已捕获 {count}/{num_samples} 样本")
            
            # 添加短暂延迟，避免CPU占用过高
            time.sleep(0.1)
            
            # 每10帧打印一次状态
            if count % 10 == 0 and count > 0:
                print(f"已捕获 {count}/{num_samples} 样本，请继续移动头部以获取不同角度")
        
        cap.release()
        print(f"已完成 {name} 的人脸样本捕获")
        
        # 检查是否捕获了足够的样本
        captured_files = len([f for f in os.listdir(person_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"实际捕获的样本数量: {captured_files}")
        
        if captured_files == 0:
            print("警告: 未捕获到任何样本，请检查摄像头和人脸检测设置")

if __name__ == "__main__":
    trainer = FaceTrainer()
    
    # 训练模式选择
    print("选择模式:")
    print("1. 从目录训练模型")
    print("2. 捕获新的人脸样本")
    
    choice = input("请输入选择 (1 或 2): ")
    
    if choice == "1":
        trainer.train_from_directory()
    elif choice == "2":
        name = input("请输入人物姓名: ")
        num_samples = int(input("请输入要捕获的样本数量 (默认20): ") or "20")
        trainer.capture_face_samples(name, num_samples)
        # 捕获完成后训练模型
        trainer.train_from_directory()
    else:
        print("无效选择")