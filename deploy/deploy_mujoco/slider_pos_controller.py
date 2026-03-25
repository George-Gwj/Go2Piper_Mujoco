import tkinter as tk
from tkinter import ttk
import threading
import time

class SliderPosController:
    def __init__(self, x_range=(0.2, 0.8), y_range=(-0.4, 0.4), z_range=(0.2, 0.8)):
        # 初始目标位置
        self.pos = [0.5, 0.0, 0.5]
        self.lock = threading.Lock()
        self.running = True
        self.root = None

        # 位置范围
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range

        # 同步事件：等待GUI初始化完成
        self.gui_ready = threading.Event()

        # 启动GUI线程
        self.gui_thread = threading.Thread(target=self._run_gui, daemon=True)
        self.gui_thread.start()

        # 等待GUI初始化完成（超时时间5秒）
        if self.gui_ready.wait(timeout=5.0):
            print("=======================================")
            print("GUI位置控制器已启动")
            print(f"X 范围: {x_range[0]} - {x_range[1]}")
            print(f"Y 范围: {y_range[0]} - {y_range[1]}")
            print(f"Z 范围: {z_range[0]} - {z_range[1]}")
            print("请使用滑动条调整机械臂末端目标位置")
            print("=======================================")
        else:
            print("⚠️ GUI初始化超时，可能无法显示窗口")

    def _create_widgets(self):
        """创建GUI控件"""
        # 标题
        title_label = tk.Label(self.root, text="end_effector_target_position", font=("Arial", 16, "bold"))
        title_label.pack(pady=10)

        # X轴控制
        x_frame = tk.Frame(self.root)
        x_frame.pack(fill=tk.X, padx=20, pady=5)

        x_label = tk.Label(x_frame, text="pos_x:", width=8)
        x_label.pack(side=tk.LEFT)

        self.x_var = tk.DoubleVar(value=self.pos[0])
        self.x_scale = tk.Scale(x_frame, from_=self.x_range[0], to=self.x_range[1],
                               orient=tk.HORIZONTAL, variable=self.x_var,
                               resolution=0.01, command=self._on_x_change)
        self.x_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.x_value_label = tk.Label(x_frame, text=f"{self.pos[0]:.3f}", width=8)
        self.x_value_label.pack(side=tk.RIGHT)

        # Y轴控制
        y_frame = tk.Frame(self.root)
        y_frame.pack(fill=tk.X, padx=20, pady=5)

        y_label = tk.Label(y_frame, text="pos_y:", width=8)
        y_label.pack(side=tk.LEFT)

        self.y_var = tk.DoubleVar(value=self.pos[1])
        self.y_scale = tk.Scale(y_frame, from_=self.y_range[0], to=self.y_range[1],
                               orient=tk.HORIZONTAL, variable=self.y_var,
                               resolution=0.01, command=self._on_y_change)
        self.y_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.y_value_label = tk.Label(y_frame, text=f"{self.pos[1]:.3f}", width=8)
        self.y_value_label.pack(side=tk.RIGHT)

        # Z轴控制
        z_frame = tk.Frame(self.root)
        z_frame.pack(fill=tk.X, padx=20, pady=5)

        z_label = tk.Label(z_frame, text="pos_z:", width=8)
        z_label.pack(side=tk.LEFT)

        self.z_var = tk.DoubleVar(value=self.pos[2])
        self.z_scale = tk.Scale(z_frame, from_=self.z_range[0], to=self.z_range[1],
                               orient=tk.HORIZONTAL, variable=self.z_var,
                               resolution=0.01, command=self._on_z_change)
        self.z_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.z_value_label = tk.Label(z_frame, text=f"{self.pos[2]:.3f}", width=8)
        self.z_value_label.pack(side=tk.RIGHT)

        # 当前目标位置显示
        info_frame = tk.Frame(self.root)
        info_frame.pack(fill=tk.X, padx=20, pady=20)

        info_title = tk.Label(info_frame, text="target_pos:", font=("Arial", 12, "bold"))
        info_title.pack()

        self.position_info = tk.Label(info_frame, text=f"X: {self.pos[0]:.3f}, Y: {self.pos[1]:.3f}, Z: {self.pos[2]:.3f}",
                                     font=("Arial", 11), fg="blue")
        self.position_info.pack(pady=5)

        # 重置按钮
        reset_button = tk.Button(self.root, text="back to initial position (0.5, 0.0, 0.5)",
                                command=self._reset_position, bg="lightcoral")
        reset_button.pack(pady=10)

    def _on_x_change(self, value):
        """X轴滑动条变化时的回调"""
        with self.lock:
            self.pos[0] = float(value)
        self.x_value_label.config(text=f"{self.pos[0]:.3f}")
        self._update_position_info()

    def _on_y_change(self, value):
        """Y轴滑动条变化时的回调"""
        with self.lock:
            self.pos[1] = float(value)
        self.y_value_label.config(text=f"{self.pos[1]:.3f}")
        self._update_position_info()

    def _on_z_change(self, value):
        """Z轴滑动条变化时的回调"""
        with self.lock:
            self.pos[2] = float(value)
        self.z_value_label.config(text=f"{self.pos[2]:.3f}")
        self._update_position_info()

    def _update_position_info(self):
        """更新位置信息显示"""
        self.position_info.config(text=f"X: {self.pos[0]:.3f}, Y: {self.pos[1]:.3f}, Z: {self.pos[2]:.3f}")

    def _reset_position(self):
        """重置位置到初始值"""
        with self.lock:
            self.pos = [0.5, 0.0, 0.5]

        # 更新滑动条
        self.x_var.set(0.5)
        self.y_var.set(0.0)
        self.z_var.set(0.5)

        # 更新显示
        self.x_value_label.config(text="0.500")
        self.y_value_label.config(text="0.000")
        self.z_value_label.config(text="0.500")
        self._update_position_info()

        print("位置已重置到初始位置 (0.5, 0.0, 0.5)")

    def _on_closing(self):
        """关闭窗口时的处理"""
        self.running = False
        if self.root:
            self.root.quit()

    def _run_gui(self):
        """运行GUI主循环（在独立线程中）"""
        try:
            print("[DEBUG] GUI线程已启动，正在创建窗口...")

            # 在GUI线程中创建tkinter对象
            self.root = tk.Tk()
            self.root.title("Position Controller")
            self.root.geometry("400x300")

            print("[DEBUG] Tkinter窗口对象已创建")

            # 创建GUI组件
            self._create_widgets()
            print("[DEBUG] GUI组件已创建")

            # 关闭窗口时的处理
            self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

            # 强制窗口置顶显示
            self.root.lift()
            self.root.attributes('-topmost', True)
            self.root.after_idle(self.root.attributes, '-topmost', False)

            # 让窗口显示出来
            self.root.update()
            self.root.deiconify()

            print("[DEBUG] GUI窗口应该已经显示")

            # 标记GUI已准备好
            self.gui_ready.set()

            # 运行主循环
            self.root.mainloop()
            print("[DEBUG] GUI mainloop已退出")

        except Exception as e:
            print(f"❌ GUI错误: {e}")
            import traceback
            traceback.print_exc()
            self.gui_ready.set()  # 即使出错也要设置，避免主线程卡住
        finally:
            self.running = False

    def get_pos_command(self):
        """提供给 MuJoCo 主循环调用的接口，获取当前目标位置"""
        with self.lock:
            return {
                'pos': self.pos.copy()
            }

    def close(self):
        """关闭控制器"""
        self.running = False
        if hasattr(self, 'root') and self.root:
            try:
                self.root.quit()
            except:
                pass
