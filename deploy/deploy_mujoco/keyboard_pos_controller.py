import threading

class KeyboardPosController:
    def __init__(self):
        # 初始目标状态：仅保留末端位置 xyz
        self.pos = [0.5, 0.0, 0.5] 

        self.running = True
        self.lock = threading.Lock()     # 线程锁，防止读写冲突
        
        print("=======================================")
        print("初始化终端指令控制器 (Terminal Controller)...")
        print("可用指令 (输入后按 Enter 执行):")
        print("  p <x> <y> <z>    : 设置机械臂末端目标位置, 如: p 0.6 0.0 0.4")
        print("  stop             : 停止并重置到初始位置")
        print("  exit / quit      : 退出仿真")
        print("=======================================")
        
        # 启动独立的后台输入线程
        self.input_thread = threading.Thread(target=self._input_loop, daemon=True)
        self.input_thread.start()

    def _input_loop(self):
        """在后台持续接收终端输入的循环"""
        while self.running:
            try:
                # 阻塞等待用户输入，去首尾空格并转小写
                cmd_str = input(">> ").strip().lower()
                if not cmd_str:
                    continue
                    
                parts = cmd_str.split()
                cmd = parts[0]
                
                if cmd in ['exit', 'quit']:
                    self.running = False
                    print("退出指令控制器...")
                    break
                    
                elif cmd == 'stop':
                    with self.lock:
                        self.pos = [0.5, 0.0, 0.5]
                    print("已重置为初始位置 (0.5, 0.0, 0.5)。")
                    
                elif cmd == 'p' or cmd == 'pos':
                    if len(parts) == 4:
                        x, y, z = map(float, parts[1:])
                        with self.lock:
                            self.pos = [x, y, z]
                        print(f"[生效] 目标位置已更新: x={x}, y={y}, z={z}")
                    else:
                        print("[错误] 格式不对。用法: p <x> <y> <z>")
                        
                else:
                    print(f"[错误] 未知指令: {cmd}")
                    
            except ValueError:
                print("[错误] 数值解析失败，请确保输入的是正确的数字。")
            except Exception as e:
                print(f"[错误] 输入处理出错: {e}")

    def get_pos_command(self):
        """提供给 MuJoCo 主循环调用的接口，仅获取当前生效的 3D 位置"""
        with self.lock:
            return {
                'pos': self.pos.copy()
            }

    def close(self):
        """关闭控制器"""
        self.running = False