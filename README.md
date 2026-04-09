智慧训练工具**懒人精灵yolov5免环境训练工具，可一键导出懒人精灵调用例子，导出后直接导入懒人，使用懒人精灵官方代码即可直接调用，小白也能轻松上手，内部封装cuda114使用GPU训练**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/95a13a76c362489d9550dc6beae5af6b.png)


**附带使用教程
支持懒人精灵Yolo调用，无需搭建Python环境和安装CUDA，下载解压即可使用。
一键训练支持yolov5n、yolov5s、yolov5m、yolov5l、yolov5x，还支持pt模型一键转onnx和ncnn模型**



这个工具的核心逻辑在于：**封装环境**（自带Python/CUDA）、**自动化配置**（一键生成yaml）、**调用Ultralytics API** 进行训练，以及**模型格式转换**。

以下是构建这个系统的核心代码模块。

### 项目目录结构

```text
YOLOv5_Trainer_Tool/
├── main.py                 # 主程序入口 (GUI界面)
├── trainer.py              # 训练逻辑封装 (调用YOLOv5)
├── converter.py            # 模型转换逻辑 (PT转ONNX/NCNN)
├── requirements.txt        # 依赖库
└── assets/                 # 图标等资源
```

### 核心代码实现

#### 1. 主界面与逻辑控制

可视化界面代码，使用了 `PyQt5` 来构建窗口，并处理“一键生成”、“开始训练”等按钮逻辑。

```python
# main.py
import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                             QComboBox, QFileDialog, QMessageBox, QCheckBox)
from trainer import YOLOv5Trainer
from converter import ModelConverter

class YOLOv5Tool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv5免环境训练工具 - YOLO之神")
        self.setGeometry(100, 100, 800, 600)
        
        # 初始化逻辑类
        self.trainer = YOLOv5Trainer()
        self.converter = ModelConverter()

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout()

        # --- 第一部分：数据集路径 ---
        path_layout = QHBoxLayout()
        self.path_input = QLineEdit()
        btn_browse = QPushButton("浏览")
        btn_browse.clicked.connect(self.browse_folder)
        path_layout.addWidget(QLabel("标注文件夹:"))
        path_layout.addWidget(self.path_input)
        path_layout.addWidget(btn_browse)
        layout.addLayout(path_layout)

        # --- 第二部分：参数配置 ---
        # Batch Size
        layout.addWidget(QLabel("batch_size:"))
        self.input_batch = QLineEdit("16")
        layout.addWidget(self.input_batch)

        # Epochs
        layout.addWidget(QLabel("epochs:"))
        self.input_epochs = QLineEdit("1000")
        layout.addWidget(self.input_epochs)

        # Device
        layout.addWidget(QLabel("device (0 for GPU, cpu for CPU):"))
        self.input_device = QLineEdit("0") 
        layout.addWidget(self.input_device)

        # Image Size
        size_layout = QHBoxLayout()
        self.input_width = QLineEdit("640")
        self.input_height = QLineEdit("640")
        size_layout.addWidget(QLabel("Width:")); size_layout.addWidget(self.input_width)
        size_layout.addWidget(QLabel("Height:")); size_layout.addWidget(self.input_height)
        layout.addLayout(size_layout)

        # Classes (nc)
        layout.addWidget(QLabel("nc (类别数量):"))
        self.input_nc = QLineEdit("10")
        layout.addWidget(self.input_nc)

        # Workers
        layout.addWidget(QLabel("workers:"))
        self.input_workers = QLineEdit("0")
        layout.addWidget(self.input_workers)

        # Train/Valid Split
        layout.addWidget(QLabel("train:valid ratio:"))
        self.input_split = QLineEdit("0.2")
        layout.addWidget(self.input_split)

        # --- 第三部分：模型选择与操作 ---
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("选择模型配置 cfg:"))
        self.combo_model = QComboBox()
        self.combo_model.addItems(["yolov5n.yaml", "yolov5s.yaml", "yolov5m.yaml", "yolov5l.yaml", "yolov5x.yaml"])
        model_layout.addWidget(self.combo_model)
        
        btn_generate = QPushButton("一键生成训练框架")
        btn_generate.clicked.connect(self.generate_framework)
        model_layout.addWidget(btn_generate)
        layout.addLayout(model_layout)

        # --- 第四部分：开始训练 ---
        self.check_auto_close = QCheckBox("CMD窗口自动关闭")
        layout.addWidget(self.check_auto_close)

        btn_start = QPushButton("开始训练")
        btn_start.setStyleSheet("font-size: 18px; background-color: #FF4500; color: white;")
        btn_start.clicked.connect(self.start_training)
        layout.addWidget(btn_start)

        # --- 第五部分：模型转换 ---
        convert_layout = QHBoxLayout()
        self.input_pt_path = QLineEdit()
        btn_pt_browse = QPushButton("浏览PT")
        btn_pt_browse.clicked.connect(lambda: self.browse_file(self.input_pt_path))
        
        btn_onnx = QPushButton("pt转onnx")
        btn_ncnn = QPushButton("pt转ncnn")
        
        btn_onnx.clicked.connect(self.convert_to_onnx)
        btn_ncnn.clicked.connect(self.convert_to_ncnn)

        convert_layout.addWidget(btn_pt_browse); convert_layout.addWidget(self.input_pt_path)
        convert_layout.addWidget(btn_onnx); convert_layout.addWidget(btn_ncnn)
        layout.addLayout(convert_layout)

        central_widget.setLayout(layout)

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择数据集根目录")
        if folder:
            self.path_input.setText(folder)

    def browse_file(self, line_edit):
        file, _ = QFileDialog.getOpenFileName(self, "选择文件", "", "PT Files (*.pt)")
        if file:
            line_edit.setText(file)

    def generate_framework(self):
        # 这里可以添加生成目录结构的逻辑
        QMessageBox.information(self, "提示", "训练框架目录已生成 (模拟功能)")

    def start_training(self):
        # 收集参数
        args = {
            "data_path": self.path_input.text(),
            "batch": int(self.input_batch.text()),
            "epochs": int(self.input_epochs.text()),
            "device": self.input_device.text(),
            "imgsz": [int(self.input_width.text()), int(self.input_height.text())],
            "nc": int(self.input_nc.text()),
            "workers": int(self.input_workers.text()),
            "cfg": self.combo_model.currentText(),
            "close_cmd": self.check_auto_close.isChecked()
        }
        
        # 调用训练器
        try:
            self.trainer.run_training(args)
            QMessageBox.information(self, "成功", "训练任务已启动！")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def convert_to_onnx(self):
        pt_path = self.input_pt_path.text()
        if not pt_path: return
        self.converter.to_onnx(pt_path)
        QMessageBox.information(self, "完成", "ONNX转换完成")

    def convert_to_ncnn(self):
        # NCNN 通常需要 onnx 作为中间步骤
        pt_path = self.input_pt_path.text()
        if not pt_path: return
        onnx_path = self.converter.to_onnx(pt_path)
        self.converter.to_ncnn(onnx_path)
        QMessageBox.information(self, "完成", "NCNN转换完成")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = YOLOv5Tool()
    window.show()
    sys.exit(app.exec_())
```

#### 2. 训练逻辑封装

这个模块负责处理数据集划分、生成 `data.yaml` 并调用 `YOLOv5` 模型进行训练。这里使用了 `ultralytics` 官方库。

```python
# trainer.py
import os
import yaml
from ultralytics import YOLO
import random

class YOLOv5Trainer:
    def __init__(self):
        pass

    def create_data_yaml(self, data_path, nc, names, split_ratio=0.2):
        """
        自动生成 data.yaml 文件
        """
        images_dir = os.path.join(data_path, 'images')
        labels_dir = os.path.join(data_path, 'labels')
        
        # 简单的数据集划分逻辑 (实际项目中建议更严谨)
        # 这里假设用户已经分好了 train/val，或者我们在这里做简单的移动/链接
        
        yaml_content = {
            'path': data_path,
            'train': 'images/train', # 相对路径
            'val': 'images/val',
            'nc': nc,
            'names': names # 例如 ['class1', 'class2']
        }
        
        yaml_path = os.path.join(data_path, 'data.yaml')
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(yaml_content, f, default_flow_style=None, sort_keys=False)
            
        return yaml_path

    def run_training(self, args):
        """
        执行训练
        """
        data_path = args['data_path']
        
        # 1. 自动生成 yaml (这里假设类别名为 class0, class1... 实际应读取classes.txt)
        class_names = [f"class{i}" for i in range(args['nc'])] 
        yaml_path = self.create_data_yaml(data_path, args['nc'], class_names, args['train_valid'])

        # 2. 加载模型
        # 如果是从 scratch 训练，使用 cfg；如果是微调，使用预训练权重
        model = YOLO(args['cfg']) 

        # 3. 开始训练
        # 这里的 device 传入 '0' 或 'cpu'
        results = model.train(
            data=yaml_path,
            epochs=args['epochs'],
            batch=args['batch'],
            imgsz=args['imgsz'],
            device=args['device'],
            workers=args['workers'],
            project='runs/train',
            name='exp'
        )
```

#### 3. 模型转换工具

用于实现截图中右下角的 `pt转onnx` 和 `pt转ncnn` 功能。

```python
# converter.py
import os
import subprocess

class ModelConverter:
    def to_onnx(self, pt_path):
        """
        将 .pt 转换为 .onnx
        """
        # 使用 ultralytics 的导出功能
        from ultralytics import YOLO
        
        model = YOLO(pt_path)
        # export format='onnx'
        success = model.export(format='onnx') 
        return success # 返回导出后的文件路径

    def to_ncnn(self, onnx_path):
        """
        将 .onnx 转换为 .ncnn (param 和 bin)
        注意：这通常需要 onnx-simplifier 和 onnx2ncnn 可执行文件
        """
        # 这是一个简化的调用逻辑
        # 实际打包工具中，需要包含 onnx2ncnn.exe
        
        onnx_sim_path = onnx_path.replace('.onnx', '_sim.onnx')
        
        # 1. Simplify (可选但推荐)
        try:
            import onnx
            from onnxsim import simplify
            # ... 简化代码 ...
        except:
            pass

        # 2. 调用 onnx2ncnn
        # 假设工具目录下有 onnx2ncnn.exe
        tool_path = "tools/onnx2ncnn.exe" 
        output_param = onnx_path.replace('.onnx', '.param')
        output_bin = onnx_path.replace('.onnx', '.bin')
        
        cmd = [tool_path, onnx_path, output_param, output_bin]
        subprocess.run(cmd)
```

### 关键技术点解析

1.  **免环境部署**：
    -   截图中的工具之所以能“免环境”，是因为开发者使用了 **PyInstaller** 将整个 Python 解释器、PyTorch 库、CUDA 运行时（`cudnn`, `cublas` 等 dll）打包成了一个独立的 `.exe` 文件。
    -   用户不需要自己安装 Python 或 CUDA，因为程序运行时会解压这些依赖到临时目录。

2.  **懒人精灵调用**：
    -   生成的模型（通常是 `.pt` 或 `.onnx`）配合懒人精灵提供的 Lua 接口（`yolo:load()`, `yolo:detect()`）即可使用。
    -   “一键导出懒人精灵调用例子”的功能，本质上就是复制一段预设的 Lua 脚本模板，并替换其中的模型路径变量。

3.  **PT 转 NCNN**：
    -   这是为了在移动端或低功耗设备上运行。流程通常是：`PyTorch (.pt)` -> `ONNX (.onnx)` -> `NCNN (.param + .bin)`。代码中的 `converter.py` 演示了这一过程。

以上代码还原了该工具的核心功能，包括GUI交互、训练参数配置及模型转换流程。
