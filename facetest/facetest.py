import lcm
import sys
import time
from threading import Thread, Lock
from robot_control_cmd_lcmt import robot_control_cmd_lcmt
from robot_control_response_lcmt import robot_control_response_lcmt
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.executors import MultiThreadedExecutor
# 修复QoS导入问题
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy  # 添加这行
import cv2
import face_recognition
import os


class Robot_Ctrl(object):
    def __init__(self):
        self.rec_thread = Thread(target=self.rec_response)
        self.send_thread = Thread(target=self.send_publish)
        self.lc_r = lcm.LCM("udpm://239.255.76.67:7670?ttl=255")
        self.lc_s = lcm.LCM("udpm://239.255.76.67:7671?ttl=255")
        self.cmd_msg = robot_control_cmd_lcmt()
        self.rec_msg = robot_control_response_lcmt()
        self.send_lock = Lock()
        self.delay_cnt = 0
        self.mode_ok = 0
        self.gait_ok = 0
        self.running = True
        self.last_life_count = 0

    def run(self):
        self.lc_r.subscribe("robot_control_response", self.msg_handler)
        self.send_thread.start()
        self.rec_thread.start()

    def msg_handler(self, channel, data):
        try:
            self.rec_msg = robot_control_response_lcmt().decode(data)
            if self.rec_msg.order_process_bar >= 95:
                self.mode_ok = self.rec_msg.mode
                self.gait_ok = self.rec_msg.gait_id
            else:
                self.mode_ok = 0
                self.gait_ok = 0
        except:
            pass

    def rec_response(self):
        while self.running:
            try:
                self.lc_r.handle()
            except:
                pass
            time.sleep(0.002)

    def wait_for_completion(self, mode, gait_id, timeout_ms):
        """等待动作完成的通用方法"""
        count = 0
        max_count = timeout_ms // 5

        while self.running and count < max_count:
            if self.mode_ok == mode and self.gait_ok == gait_id:
                return True
            time.sleep(0.005)
            count += 1

        return False

    def Wait_finish_10(self, mode, gait_id):
        return self.wait_for_completion(mode, gait_id, 10000)

    def Wait_finish_5(self, mode, gait_id):
        return self.wait_for_completion(mode, gait_id, 5000)

    def Wait_finish_3(self, mode, gait_id):
        return self.wait_for_completion(mode, gait_id, 3000)

    def send_publish(self):
        while self.running:
            self.send_lock.acquire()
            if self.delay_cnt > 20:
                try:
                    self.lc_s.publish("robot_control_cmd", self.cmd_msg.encode())
                except:
                    pass
                self.delay_cnt = 0
            self.delay_cnt += 1
            self.send_lock.release()
            time.sleep(0.005)

    def Send_cmd(self, msg):
        self.send_lock.acquire()
        self.delay_cnt = 50
        self.cmd_msg = msg
        self.last_life_count = msg.life_count
        self.send_lock.release()

    def quit(self):
        self.running = False
        try:
            self.rec_thread.join(timeout=1.0)
            self.send_thread.join(timeout=1.0)
        except:
            pass


class FaceRecognition(Node):
    def __init__(self):
        super().__init__('face_recognition_node')
        self.bridge = CvBridge()
        self.current_person = None
        self.current_confidence = 0.0
        self.lock = Lock()
        self.recognition_enabled = True

        # 修复QoS配置 - 使用正确的导入:cite[2]:cite[4]
        qos_profile = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # 图像数据通常使用BEST_EFFORT:cite[4]
            history=QoSHistoryPolicy.KEEP_LAST
        )

        self.subscription = self.create_subscription(
            Image,
            'image',
            self.image_callback,
            qos_profile)  # 应用QoS配置:cite[2]

        # 加载已知人脸
        self.known_faces = self.load_known_faces()
        self.known_face_names = list(self.known_faces.keys())
        self.last_recognition_time = 0
        self.recognition_interval = 1.0  # 每秒识别一次

    def load_known_faces(self):
        """加载known_faces目录中的人脸"""
        known_faces_dir = 'known_faces'
        known_faces = {}
        os.makedirs(known_faces_dir, exist_ok=True)

        if os.path.exists(known_faces_dir):
            for filename in os.listdir(known_faces_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    try:
                        person_name = os.path.splitext(filename)[0]
                        image_path = os.path.join(known_faces_dir, filename)
                        image = face_recognition.load_image_file(image_path)
                        encodings = face_recognition.face_encodings(image)

                        if encodings:
                            known_faces[person_name] = encodings[0]
                            self.get_logger().info(f"已加载: {person_name}")
                    except Exception as e:
                        self.get_logger().error(f"加载人脸 {filename} 时出错: {e}")

        return known_faces

    def image_callback(self, msg):
        """处理图像并识别人脸"""
        if not self.recognition_enabled:
            return

        current_time = time.time()
        if current_time - self.last_recognition_time < self.recognition_interval:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

            # 检测人脸
            face_locations = face_recognition.face_locations(rgb_image)
            if not face_locations:
                with self.lock:
                    self.current_person = None
                    self.current_confidence = 0.0
                self.last_recognition_time = current_time
                return

            # 获取人脸编码
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

            for face_encoding in face_encodings:
                name, confidence = self.recognize_person(face_encoding)
                with self.lock:
                    self.current_person = name
                    self.current_confidence = confidence

                self.last_recognition_time = current_time
                break

        except Exception as e:
            self.get_logger().error(f"图像处理错误: {e}")

    def set_recognition_enabled(self, enabled):
        """设置人脸识别是否启用"""
        self.recognition_enabled = enabled

    def get_current_person(self):
        """获取当前识别到的人脸信息"""
        with self.lock:
            return self.current_person, self.current_confidence

    def recognize_person(self, face_encoding):
        """识别单个人脸"""
        if not self.known_faces:
            return "Unknown", 0.0

        best_match = "Unknown"
        best_distance = 1.0

        for name, known_encoding in self.known_faces.items():
            distance = face_recognition.face_distance([known_encoding], face_encoding)[0]
            if distance < best_distance:
                best_distance = distance
                best_match = name

        confidence = max(0.0, 1.0 - best_distance)
        return best_match, confidence


def create_robot_command():
    """创建新的机器人命令"""
    msg = robot_control_cmd_lcmt()
    msg.mode = 0
    msg.gait_id = 0
    msg.vel_des = [0.0, 0.0, 0.0]
    msg.duration = 0
    msg.step_height = [0.0, 0.0]
    msg.life_count = 0
    return msg


def execute_robot_action(ctrl, mode, gait_id, vel_des=None, duration=0, step_height=None, wait_func=None):
    """执行机器人动作"""
    msg = create_robot_command()
    msg.mode = mode
    msg.gait_id = gait_id

    if vel_des is not None:
        msg.vel_des = vel_des
    if duration > 0:
        msg.duration = duration
    if step_height is not None:
        msg.step_height = step_height

    msg.life_count = ctrl.last_life_count + 1
    ctrl.Send_cmd(msg)

    if wait_func:
        return wait_func(mode, gait_id)
    return True


def standup(ctrl):
    """站立动作"""
    print("执行站立动作...")
    return execute_robot_action(ctrl, 12, 0, wait_func=ctrl.Wait_finish_10)


def wag_tail(ctrl):
    """摇尾巴动作"""
    return execute_robot_action(ctrl, 62, 11, [0.1, 0, 0], 2000, [0.03, 0.03])


def turn_circle(ctrl):
    """转圈动作"""
    return execute_robot_action(ctrl, 11, 27, [0, 0, 0.5], 4000, [0.05, 0.05])


def move_backward(ctrl):
    """后退动作"""
    return execute_robot_action(ctrl, 11, 27, [-0.2, 0, 0], 3000, [0.05, 0.05])


def stand_still(ctrl):
    """站立不动"""
    return execute_robot_action(ctrl, 7, 0, wait_func=ctrl.Wait_finish_3)


def alert_pose(ctrl):
    """警戒姿势"""
    return execute_robot_action(ctrl, 7, 0)


def continuous_face_recognition_loop(ctrl, face_recognition_node):
    """持续的人脸识别循环"""
    print("开始持续人脸识别循环...")
    print("按 Ctrl+C 停止程序")

    last_person = None
    action_start_time = 0
    action_cooldown = 3.0  # 动作切换冷却时间

    face_recognition_node.set_recognition_enabled(True)

    while ctrl.running:
        try:
            current_time = time.time()
            person, confidence = face_recognition_node.get_current_person()

            # 只有当识别到人脸且置信度足够高时才处理
            if person and confidence > 0.6:
                # 检测到人脸变化或新的人脸
                if person != last_person or current_time - action_start_time > 10.0:
                    # 先恢复到站立状态
                    if last_person is not None:
                        print(f"人脸变化: {last_person} -> {person}, 恢复站立")
                        standup(ctrl)
                        time.sleep(1.0)  # 给站立动作一些时间

                    # 执行新人脸对应的动作
                    print(f"识别到: {person} (置信度: {confidence:.2f}), 执行对应动作")

                    if person == "person1":
                        wag_tail(ctrl)
                    elif person == "person2":
                        turn_circle(ctrl)
                    elif person == "person3":
                        move_backward(ctrl)
                    else:
                        alert_pose(ctrl)

                    last_person = person
                    action_start_time = current_time

                # 持续执行当前动作（每5秒重新发送一次命令）
                elif current_time - action_start_time > 5.0:
                    if person == "person1":
                        wag_tail(ctrl)
                    elif person == "person2":
                        turn_circle(ctrl)
                    elif person == "person3":
                        move_backward(ctrl)

                    action_start_time = current_time
                    print(f"持续执行 {person} 的动作")

            # 没有人脸或置信度不足时，保持站立
            elif last_person is not None and current_time - action_start_time > action_cooldown:
                print("未检测到有效人脸，恢复站立")
                standup(ctrl)
                last_person = None

            time.sleep(0.1)  # 降低CPU使用率

        except KeyboardInterrupt:
            print("\n收到中断信号，停止程序...")
            break
        except Exception as e:
            print(f"识别循环出错: {e}")
            time.sleep(1.0)


def spin_executor(executor, face_recognition_node):
    try:
        executor.spin()
    except Exception as e:
        print(f"Executor error: {e}")
    finally:
        try:
            face_recognition_node.destroy_node()
        except:
            pass


def main():
    print("初始化机器人控制系统...")
    ctrl = Robot_Ctrl()
    ctrl.run()

    print("初始化ROS2节点...")
    rclpy.init()
    face_recognition_node = FaceRecognition()
    executor = MultiThreadedExecutor()
    executor.add_node(face_recognition_node)

    spin_thread = Thread(target=spin_executor, args=(executor, face_recognition_node))
    spin_thread.daemon = True
    spin_thread.start()

    try:
        # 等待系统初始化
        print("系统初始化中...")
        time.sleep(2)

        print("已知人脸:", face_recognition_node.known_face_names)

        # 执行站立动作
        if standup(ctrl):
            print("✓ 机器人已成功站立")
        else:
            print("⚠ 机器人站立可能未完成，继续执行...")

        # 开始持续的人脸识别循环
        continuous_face_recognition_loop(ctrl, face_recognition_node)

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 清理资源
        print("正在清理资源...")
        try:
            face_recognition_node.set_recognition_enabled(False)
        except:
            pass

        # 恢复到站立状态
        try:
            stand_still(ctrl)
            time.sleep(1.0)
        except:
            pass

        try:
            executor.shutdown()
        except:
            pass

        ctrl.quit()

        try:
            rclpy.shutdown()
        except:
            pass

        print("程序退出")


if __name__ == '__main__':
    main()
