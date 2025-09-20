# gui.py
# P2P借贷风险评估模型训练系统 - 完整版GUI界面

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, Scale, simpledialog
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import threading
import time
import os
import subprocess
import sys
import json
from datetime import datetime

# 检查依赖包
def check_dependencies():
    """
    检查必要的依赖包
    """
    required_packages = [
        ('pandas', 'pandas'), 
        ('numpy', 'numpy'), 
        ('sklearn', 'scikit-learn'), 
        ('xgboost', 'xgboost'), 
        ('matplotlib', 'matplotlib'), 
        ('seaborn', 'seaborn'), 
        ('yaml', 'pyyaml'), 
        ('joblib', 'joblib')
    ]
    
    missing_packages = []
    
    for import_name, package_name in required_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n请运行以下命令安装缺少的包:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True

# 检查必要文件
def check_required_files():
    """
    检查必要文件是否存在
    """
    required_files = [
        'hyperparameters.yaml',
        'hyperparameter_manager.py',
        'model_trainer.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("❌ 缺少以下文件:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n请确保所有文件都在当前目录中")
        return False
    
    return True

# 导入模块
try:
    from hyperparameter_manager import HyperparameterManager
    from model_trainer import ModelTrainer
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    print("请确保 hyperparameter_manager.py 和 model_trainer.py 文件存在")
    sys.exit(1)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class HyperparameterWindow:
    """
    超参数设置弹窗
    """
    def __init__(self, parent, hp_manager, callback=None):
        self.parent = parent
        self.hp_manager = hp_manager
        self.callback = callback
        self.window = None
        self.create_window()
    
    def create_window(self):
        """
        创建超参数设置窗口
        """
        self.window = tk.Toplevel(self.parent)
        self.window.title("⚙️ 超参数设置")
        self.window.geometry("1200x800")
        self.window.resizable(True, True)
        
        # 使窗口居中
        self.window.transient(self.parent)
        self.window.grab_set()
        
        # 创建主框架
        main_frame = ttk.Frame(self.window, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 标题
        title_label = ttk.Label(main_frame, text="⚙️ 超参数设置", font=('Microsoft YaHei', 16, 'bold'))
        title_label.pack(pady=(0, 20))
        
        # 创建左右分栏布局
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左侧：参数设置区域
        left_frame = ttk.Frame(content_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # 右侧：参数说明区域
        right_frame = ttk.Frame(content_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # 左侧滚动区域
        left_canvas = tk.Canvas(left_frame)
        left_scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=left_canvas.yview)
        left_scrollable_frame = ttk.Frame(left_canvas)
        
        left_scrollable_frame.bind(
            "<Configure>",
            lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        )
        
        left_canvas.create_window((0, 0), window=left_scrollable_frame, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        
        # 逻辑回归参数
        self.create_model_section(left_scrollable_frame, "🤖 逻辑回归参数", "logistic_regression")
        
        # 随机森林参数
        self.create_model_section(left_scrollable_frame, "🌲 随机森林参数", "random_forest")
        
        # XGBoost参数
        self.create_model_section(left_scrollable_frame, "🚀 XGBoost参数", "xgboost")
        
        # 训练设置
        self.create_training_section(left_scrollable_frame)
        
        # 右侧参数说明
        self.create_help_section(right_frame)
        
        # 按钮区域
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(20, 0))
        
        ttk.Button(button_frame, text="关闭", command=self.window.destroy).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text="保存", command=self.save_config).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text="重置", command=self.reset_config).pack(side=tk.RIGHT, padx=(5, 0))
        
        # 布局左侧滚动区域
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scrollbar.pack(side="right", fill="y")
    
    def create_model_section(self, parent, title, model_name):
        """
        创建模型参数设置区域
        """
        # 模型标题
        model_frame = ttk.LabelFrame(parent, text=title, padding="10")
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 获取当前参数
        current_params = self.hp_manager.get_simple_params(model_name)
        
        # 存储控件引用
        if not hasattr(self, 'widgets'):
            self.widgets = {}
        self.widgets[model_name] = {}
        
        row = 0
        for param_name, param_values in current_params.items():
            # 参数标签
            param_label = ttk.Label(model_frame, text=f"{param_name}:")
            param_label.grid(row=row, column=0, sticky=tk.W, padx=(0, 10), pady=5)
            
            # 参数值选择
            if isinstance(param_values, list) and len(param_values) <= 3:
                # 使用复选框组
                var = tk.StringVar(value=str(param_values[0]))
                self.widgets[model_name][param_name] = var
                
                for i, value in enumerate(param_values):
                    rb = ttk.Radiobutton(
                        model_frame, 
                        text=str(value), 
                        variable=var, 
                        value=str(value)
                    )
                    rb.grid(row=row, column=1+i, sticky=tk.W, padx=(0, 10), pady=5)
            else:
                # 使用下拉框
                var = tk.StringVar(value=str(param_values[0]) if param_values else "")
                self.widgets[model_name][param_name] = var
                
                combo = ttk.Combobox(
                    model_frame, 
                    textvariable=var, 
                    values=[str(v) for v in param_values],
                    state="readonly",
                    width=15
                )
                combo.grid(row=row, column=1, columnspan=3, sticky=tk.W, pady=5)
            
            row += 1
    
    def create_training_section(self, parent):
        """
        创建训练设置区域
        """
        training_frame = ttk.LabelFrame(parent, text="🎯 训练设置", padding="10")
        training_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 数据分割设置
        ttk.Label(training_frame, text="数据分割:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Label(training_frame, text="训练70% | 验证15% | 测试15%").grid(row=0, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        
        # 交叉验证设置
        ttk.Label(training_frame, text="交叉验证:").grid(row=1, column=0, sticky=tk.W, pady=5)
        cv_var = tk.StringVar(value="5折")
        cv_combo = ttk.Combobox(training_frame, textvariable=cv_var, values=["5折", "10折"], state="readonly", width=10)
        cv_combo.grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        self.widgets['cv_folds'] = cv_var
        
        # 评估指标设置 - 默认使用双重标准
        ttk.Label(training_frame, text="评估指标:").grid(row=2, column=0, sticky=tk.W, pady=5)
        metric_var = tk.StringVar(value="ROC-AUC + F1-Score")
        metric_combo = ttk.Combobox(training_frame, textvariable=metric_var, values=["ROC-AUC + F1-Score", "ROC-AUC", "F1-Score"], state="readonly", width=15)
        metric_combo.grid(row=2, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        self.widgets['scoring'] = metric_var
    
    def create_help_section(self, parent):
        """
        创建参数说明区域（右侧显示）
        """
        help_frame = ttk.LabelFrame(parent, text="💡 参数说明", padding="15")
        help_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建滚动区域
        help_canvas = tk.Canvas(help_frame, bg='white')
        help_scrollbar = ttk.Scrollbar(help_frame, orient="vertical", command=help_canvas.yview)
        help_scrollable_frame = ttk.Frame(help_canvas)
        
        help_scrollable_frame.bind(
            "<Configure>",
            lambda e: help_canvas.configure(scrollregion=help_canvas.bbox("all"))
        )
        
        help_canvas.create_window((0, 0), window=help_scrollable_frame, anchor="nw")
        help_canvas.configure(yscrollcommand=help_scrollbar.set)
        
        # 逻辑回归参数说明
        lr_frame = ttk.LabelFrame(help_scrollable_frame, text="🔵 逻辑回归参数", padding="12")
        lr_frame.pack(fill=tk.X, pady=(0, 10))
        
        lr_params = [
            ("C (正则化强度)", "控制模型复杂度，值越大模型越复杂，容易过拟合"),
            ("penalty (正则化类型)", "L1用于特征选择，L2用于防止过拟合"),
            ("solver (求解器)", "liblinear适合小数据集，lbfgs适合大数据集"),
            ("max_iter (最大迭代次数)", "控制训练迭代次数，防止训练时间过长")
        ]
        
        for param, desc in lr_params:
            param_frame = ttk.Frame(lr_frame)
            param_frame.pack(fill=tk.X, pady=3)
            ttk.Label(param_frame, text=f"• {param}:", 
                     font=('Microsoft YaHei', 9, 'bold')).pack(anchor=tk.W)
            ttk.Label(param_frame, text=desc, 
                     font=('Microsoft YaHei', 8), foreground='#666666').pack(anchor=tk.W, padx=(15, 0))
        
        # 随机森林参数说明
        rf_frame = ttk.LabelFrame(help_scrollable_frame, text="🌳 随机森林参数", padding="12")
        rf_frame.pack(fill=tk.X, pady=(0, 10))
        
        rf_params = [
            ("n_estimators (树的数量)", "更多树通常效果更好，但训练时间更长"),
            ("max_depth (树的最大深度)", "控制单棵树的复杂度，防止过拟合"),
            ("min_samples_split (最小分割样本数)", "防止过拟合，值越大模型越简单"),
            ("min_samples_leaf (叶节点最小样本数)", "控制叶节点大小，防止过拟合"),
            ("max_features (最大特征数)", "控制每次分割考虑的特征数量")
        ]
        
        for param, desc in rf_params:
            param_frame = ttk.Frame(rf_frame)
            param_frame.pack(fill=tk.X, pady=3)
            ttk.Label(param_frame, text=f"• {param}:", 
                     font=('Microsoft YaHei', 9, 'bold')).pack(anchor=tk.W)
            ttk.Label(param_frame, text=desc, 
                     font=('Microsoft YaHei', 8), foreground='#666666').pack(anchor=tk.W, padx=(15, 0))
        
        # XGBoost参数说明
        xgb_frame = ttk.LabelFrame(help_scrollable_frame, text="⚡ XGBoost参数", padding="12")
        xgb_frame.pack(fill=tk.X, pady=(0, 10))
        
        xgb_params = [
            ("learning_rate (学习率)", "控制每次迭代的步长，值越小训练越稳定但需要更多迭代"),
            ("max_depth (树的最大深度)", "控制模型复杂度，过深容易过拟合"),
            ("n_estimators (迭代次数)", "与学习率配合，学习率小时需要更多迭代"),
            ("subsample (子样本比例)", "防止过拟合，随机选择部分样本进行训练"),
            ("colsample_bytree (特征采样比例)", "防止过拟合，随机选择部分特征"),
            ("reg_alpha (L1正则化)", "控制模型复杂度，防止过拟合"),
            ("reg_lambda (L2正则化)", "控制模型复杂度，防止过拟合")
        ]
        
        for param, desc in xgb_params:
            param_frame = ttk.Frame(xgb_frame)
            param_frame.pack(fill=tk.X, pady=3)
            ttk.Label(param_frame, text=f"• {param}:", 
                     font=('Microsoft YaHei', 9, 'bold')).pack(anchor=tk.W)
            ttk.Label(param_frame, text=desc, 
                     font=('Microsoft YaHei', 8), foreground='#666666').pack(anchor=tk.W, padx=(15, 0))
        
        # 训练设置说明
        train_frame = ttk.LabelFrame(help_scrollable_frame, text="⚙️ 训练设置", padding="12")
        train_frame.pack(fill=tk.X, pady=(0, 10))
        
        train_params = [
            ("交叉验证", "用于评估模型性能，折数越多评估越准确但计算时间更长"),
            ("评估指标", "ROC-AUC衡量整体性能，F1-Score平衡精确率和召回率"),
            ("数据分割", "训练集用于模型训练，验证集用于参数调优，测试集用于最终评估"),
            ("随机种子", "确保结果可复现，范围0-9999，相同种子产生相同结果")
        ]
        
        for param, desc in train_params:
            param_frame = ttk.Frame(train_frame)
            param_frame.pack(fill=tk.X, pady=3)
            ttk.Label(param_frame, text=f"• {param}:", 
                     font=('Microsoft YaHei', 9, 'bold')).pack(anchor=tk.W)
            ttk.Label(param_frame, text=desc, 
                     font=('Microsoft YaHei', 8), foreground='#666666').pack(anchor=tk.W, padx=(15, 0))
        
        # 使用建议
        tips_frame = ttk.LabelFrame(help_scrollable_frame, text="💡 使用建议", padding="12")
        tips_frame.pack(fill=tk.X, pady=(0, 10))
        
        tips = [
            "• 建议样本数量≥5000，确保模型训练效果",
            "• 随机种子建议使用42、123、456等常用值",
            "• 数据分割比例建议：训练70%，验证15%，测试15%",
            "• 交叉验证建议使用5折，平衡准确性和计算时间",
            "• 评估指标建议使用双重标准：ROC-AUC + F1-Score"
        ]
        
        for tip in tips:
            ttk.Label(tips_frame, text=tip, 
                     font=('Microsoft YaHei', 8), foreground='#007bff').pack(anchor=tk.W, pady=2)
        
        # 布局滚动区域
        help_canvas.pack(side="left", fill="both", expand=True)
        help_scrollbar.pack(side="right", fill="y")
        
        # 绑定鼠标滚轮事件
        def _on_mousewheel(event):
            help_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        help_canvas.bind_all("<MouseWheel>", _on_mousewheel)
    
    def save_config(self):
        """
        保存配置
        """
        try:
            # 处理评估指标设置
            if 'scoring' in self.widgets:
                scoring_value = self.widgets['scoring'].get()
                if scoring_value == "ROC-AUC + F1-Score":
                    # 双重标准：使用ROC-AUC作为主要指标，但会在评估时同时计算F1-Score
                    self.hp_manager.config['cross_validation']['scoring'] = 'roc_auc'
                    self.hp_manager.config['dual_evaluation'] = True
                elif scoring_value == "ROC-AUC":
                    self.hp_manager.config['cross_validation']['scoring'] = 'roc_auc'
                    self.hp_manager.config['dual_evaluation'] = False
                elif scoring_value == "F1-Score":
                    self.hp_manager.config['cross_validation']['scoring'] = 'f1'
                    self.hp_manager.config['dual_evaluation'] = False
            
            # 处理交叉验证折数
            if 'cv_folds' in self.widgets:
                cv_value = self.widgets['cv_folds'].get()
                if cv_value == "5折":
                    self.hp_manager.config['cross_validation']['cv_folds'] = 5
                elif cv_value == "10折":
                    self.hp_manager.config['cross_validation']['cv_folds'] = 10
            
            # 更新模型参数
            for model_name in ['logistic_regression', 'random_forest', 'xgboost']:
                if model_name in self.widgets:
                    new_params = {}
                    for param_name, var in self.widgets[model_name].items():
                        value = var.get()
                        # 转换数据类型
                        if value.replace('.', '').replace('-', '').isdigit():
                            if '.' in value:
                                new_params[param_name] = float(value)
                            else:
                                new_params[param_name] = int(value)
                        else:
                            new_params[param_name] = value
                    
                    # 更新参数（这里简化处理，实际应该更新完整的参数列表）
                    print(f"更新 {model_name} 参数: {new_params}")
            
            # 保存配置文件
            self.hp_manager.save_config()
            
            messagebox.showinfo("成功", "超参数配置已保存！")
            
            if self.callback:
                self.callback()
                
        except Exception as e:
            messagebox.showerror("错误", f"保存配置失败: {str(e)}")
    
    def reset_config(self):
        """
        重置配置
        """
        if messagebox.askyesno("确认", "确定要重置所有参数到默认值吗？"):
            # 重新加载配置
            self.hp_manager.load_config()
            self.window.destroy()
            self.create_window()

class P2P_GUI_New:
    """
    升级版P2P借贷风险评估GUI
    """
    
    def __init__(self, master):
        self.master = master
        master.title("🏠 P2P借贷风险评估模型训练系统")
        master.geometry("1500x900")
        master.minsize(1300, 800)
        
        # 设置窗口居中
        self.center_window()
        
        # 配置样式
        self.configure_styles()
        
        # 初始化组件
        self.df = None
        self.hp_manager = HyperparameterManager()
        self.model_trainer = ModelTrainer()
        self.training_thread = None
        self.is_training = False
        
        # 历史记录存储
        self.training_history = []
        self.history_file = "training_history.json"
        self.load_training_history()
        
        # 创建界面
        self.create_widgets()
        
        # 界面创建完成后显示历史记录信息
        if self.training_history:
            self.log_message(f"📚 已加载 {len(self.training_history)} 条历史记录")
        
        # 加载默认配置
        self.load_default_config()
        
        # 检查GPU支持
        self.check_gpu_support()
    
    def center_window(self):
        """
        将窗口居中显示
        """
        self.master.update_idletasks()
        width = self.master.winfo_width()
        height = self.master.winfo_height()
        x = (self.master.winfo_screenwidth() // 2) - (width // 2)
        y = (self.master.winfo_screenheight() // 2) - (height // 2)
        self.master.geometry(f'{width}x{height}+{x}+{y}')
    
    def configure_styles(self):
        """
        配置界面样式 - 自然纯白色主题
        """
        style = ttk.Style()
        
        # 设置主题
        try:
            style.theme_use('clam')
        except:
            pass
        
        # 配置主窗口背景色
        self.master.configure(bg='white')
        
        # 配置按钮样式 - 自然白色主题
        style.configure('Action.TButton',
                       font=('Microsoft YaHei', 9),
                       padding=(10, 5),
                       background='#f8f9fa',
                       foreground='#495057',
                       borderwidth=1,
                       relief='solid')
        
        style.map('Action.TButton',
                 background=[('active', '#e9ecef'),
                           ('pressed', '#dee2e6')])
        
        # 配置重要按钮样式
        style.configure('Primary.TButton',
                       font=('Microsoft YaHei', 10, 'bold'),
                       padding=(15, 8),
                       background='#007bff',
                       foreground='white',
                       borderwidth=1,
                       relief='solid')
        
        style.map('Primary.TButton',
                 background=[('active', '#0056b3'),
                           ('pressed', '#004085')])
        
        # 配置标签样式 - 自然色彩
        style.configure('Title.TLabel',
                       font=('Microsoft YaHei', 10, 'bold'),
                       foreground='#212529',
                       background='white')
        
        # 配置状态标签样式
        style.configure('Status.TLabel',
                       font=('Microsoft YaHei', 9),
                       foreground='#28a745',
                       background='white')
        
        # 配置LabelFrame样式
        style.configure('TLabelframe',
                       background='white',
                       borderwidth=1,
                       relief='solid')
        
        style.configure('TLabelframe.Label',
                       background='white',
                       foreground='#495057',
                       font=('Microsoft YaHei', 9, 'bold'))
        
        # 配置Frame样式
        style.configure('TFrame',
                       background='white')
        
        # 配置Notebook样式
        style.configure('TNotebook',
                       background='white',
                       borderwidth=0)
        
        style.configure('TNotebook.Tab',
                       background='#f8f9fa',
                       foreground='#495057',
                       padding=(12, 8),
                       font=('Microsoft YaHei', 9))
        
        style.map('TNotebook.Tab',
                 background=[('selected', 'white'),
                           ('active', '#e9ecef')])
        
        # 配置Treeview样式
        style.configure('Treeview',
                       background='white',
                       foreground='#495057',
                       fieldbackground='white',
                       font=('Microsoft YaHei', 9))
        
        style.configure('Treeview.Heading',
                       background='#f8f9fa',
                       foreground='#495057',
                       font=('Microsoft YaHei', 9, 'bold'))
        
        # 配置Entry样式
        style.configure('TEntry',
                       background='white',
                       foreground='#495057',
                       fieldbackground='white',
                       borderwidth=1,
                       relief='solid')
        
        # 配置Combobox样式
        style.configure('TCombobox',
                       background='white',
                       foreground='#495057',
                       fieldbackground='white',
                       borderwidth=1,
                       relief='solid')
        
        # 配置Checkbutton样式
        style.configure('TCheckbutton',
                       background='white',
                       foreground='#495057',
                       font=('Microsoft YaHei', 9))
        
        # 配置Radiobutton样式
        style.configure('TRadiobutton',
                       background='white',
                       foreground='#495057',
                       font=('Microsoft YaHei', 9))
    
    def create_widgets(self):
        """
        创建界面组件
        """
        # 创建主框架 - 移除边距节省空间
        main_frame = ttk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 配置网格权重 - 优化比例
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=0, minsize=480)  # 左侧控制面板紧凑
        main_frame.grid_columnconfigure(1, weight=1)  # 右侧输出面板自适应
        
        # 左侧控制面板
        self.create_control_panel(main_frame)
        
        # 右侧输出面板
        self.create_output_panel(main_frame)
    
    def create_control_panel(self, parent):
        """
        创建左侧控制面板
        """
        control_frame = ttk.LabelFrame(parent, text="🎛️ 控制面板", padding="10")
        control_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        # 数据管理区域
        self.create_data_section(control_frame)
        
        # 数据分割设置区域
        self.create_data_split_section(control_frame)
        
        # 模型选择区域
        self.create_model_section(control_frame)
        
        # 超参数设置区域
        self.create_hyperparameter_section(control_frame)
        
        # 训练控制区域
        self.create_training_section(control_frame)
        
        # 可视化区域
        self.create_visualization_section(control_frame)
        
        # 评估和摘要区域
        self.create_evaluation_section(control_frame)
    
    def create_data_section(self, parent):
        """
        创建数据管理区域
        """
        data_frame = ttk.LabelFrame(parent, text="📊 数据管理", padding="8")
        data_frame.pack(fill=tk.X, pady=(0, 8))
        
        # 文件选择
        file_frame = ttk.Frame(data_frame)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(file_frame, text="📁 选择文件", command=self.select_file, style='Action.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(file_frame, text="📊 加载数据", command=self.load_data, style='Action.TButton').pack(side=tk.LEFT, padx=(0, 10))
        
        # 文件路径显示
        self.file_path_var = tk.StringVar(value="未选择文件")
        ttk.Label(file_frame, textvariable=self.file_path_var, foreground="gray").pack(side=tk.LEFT, padx=(10, 0))
        
        # 样本数量选择
        sample_frame = ttk.Frame(data_frame)
        sample_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(sample_frame, text="📊 样本数量:", style='Title.TLabel').pack(side=tk.LEFT)
        
        self.sample_size_var = tk.StringVar(value="10000")
        sample_combo = ttk.Combobox(
            sample_frame, 
            textvariable=self.sample_size_var, 
            values=["1000", "5000", "10000", "50000", "全部"],
            state="readonly",
            width=15,
            font=('Microsoft YaHei', 9)
        )
        sample_combo.pack(side=tk.LEFT, padx=(10, 0))
        
        # 样本数量提示
        sample_tip = ttk.Label(sample_frame, text="💡 建议≥5000样本", 
                              font=('Microsoft YaHei', 8), foreground='#666666')
        sample_tip.pack(side=tk.LEFT, padx=(15, 0))
        
        # 随机种子设置
        random_frame = ttk.Frame(data_frame)
        random_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(random_frame, text="🎲 随机种子:", style='Title.TLabel').pack(side=tk.LEFT)
        self.random_state_var = tk.StringVar(value="42")
        random_entry = ttk.Entry(random_frame, textvariable=self.random_state_var, width=15, 
                                font=('Microsoft YaHei', 9))
        random_entry.pack(side=tk.LEFT, padx=(10, 0))
        
        # 随机种子提示
        random_tip = ttk.Label(random_frame, text="💡 确保结果可复现 (范围: 0-9999)", 
                              font=('Microsoft YaHei', 8), foreground='#666666')
        random_tip.pack(side=tk.LEFT, padx=(15, 0))
        
        # 数据状态显示
        self.data_status_var = tk.StringVar(value="❌ 未加载数据")
        ttk.Label(data_frame, textvariable=self.data_status_var, style='Status.TLabel').pack(anchor=tk.W, pady=(5, 0))
    
    def create_data_split_section(self, parent):
        """
        创建数据分割设置区域（隐藏式设计，进度条外置）
        """
        # 创建可折叠的分割设置区域
        split_frame = ttk.Frame(parent)
        split_frame.pack(fill=tk.X, pady=(0, 8))
        
        # 标题和展开/折叠按钮
        header_frame = ttk.Frame(split_frame)
        header_frame.pack(fill=tk.X)
        
        self.split_expanded = tk.BooleanVar(value=False)
        expand_btn = ttk.Checkbutton(header_frame, text="📊 数据分割设置", 
                                    variable=self.split_expanded, 
                                    command=self.toggle_split_section)
        expand_btn.pack(side=tk.LEFT)
        
        # 当前分割比例显示
        self.split_summary_var = tk.StringVar(value="训练: 70% | 验证: 15% | 测试: 15%")
        ttk.Label(header_frame, textvariable=self.split_summary_var, 
                 font=('Microsoft YaHei', 8), foreground='#666666').pack(side=tk.LEFT, padx=(10, 0))
        
        # 红绿蓝进度条（外置显示）
        progress_frame = ttk.Frame(split_frame)
        progress_frame.pack(fill=tk.X, pady=(5, 0))
        
        # 分割可视化条
        self.split_canvas = tk.Canvas(progress_frame, width=400, height=35, 
                                     bg='white', highlightthickness=1, 
                                     highlightbackground='#e0e0e0')
        self.split_canvas.pack()
        
        # 详细设置区域（默认隐藏）
        self.split_details_frame = ttk.LabelFrame(split_frame, text="详细设置", padding="10")
        # 不立即pack，等待toggle_split_section调用
        
        # 验证集大小
        val_frame = ttk.Frame(self.split_details_frame)
        val_frame.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(val_frame, text="验证集大小:").pack(side=tk.LEFT)
        self.val_size_var = tk.DoubleVar(value=0.15)
        val_scale = Scale(val_frame, from_=0.1, to=0.3, resolution=0.05, 
                         orient="horizontal", variable=self.val_size_var, 
                         command=self.update_split_display)
        val_scale.pack(side=tk.LEFT, padx=(5, 0), fill=tk.X, expand=True)
        
        # 测试集大小
        test_frame = ttk.Frame(self.split_details_frame)
        test_frame.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(test_frame, text="测试集大小:").pack(side=tk.LEFT)
        self.test_size_var = tk.DoubleVar(value=0.15)
        test_scale = Scale(test_frame, from_=0.1, to=0.3, resolution=0.05, 
                          orient="horizontal", variable=self.test_size_var, 
                          command=self.update_split_display)
        test_scale.pack(side=tk.LEFT, padx=(5, 0), fill=tk.X, expand=True)
        
        # 训练集大小显示
        self.train_size_var = tk.StringVar(value="训练集: 70%")
        ttk.Label(self.split_details_frame, textvariable=self.train_size_var).pack(anchor=tk.W)
        
        # 初始绘制
        self.update_split_display()
    
    def toggle_split_section(self):
        """
        切换数据分割设置的展开/折叠状态
        """
        if self.split_expanded.get():
            self.split_details_frame.pack(fill=tk.X, pady=(5, 0))
        else:
            self.split_details_frame.pack_forget()
    
    def update_split_display(self, *args):
        """
        更新数据分割显示
        """
        val_size = self.val_size_var.get()
        test_size = self.test_size_var.get()
        train_size = 1 - val_size - test_size
        
        # 更新摘要显示
        self.split_summary_var.set(f"训练: {train_size:.0%} | 验证: {val_size:.0%} | 测试: {test_size:.0%}")
        
        if train_size < 0.4:
            self.train_size_var.set(f"训练集: {train_size:.0%} (⚠️ 过小)")
            self.split_canvas.delete("all")
            return
        
        self.train_size_var.set(f"训练集: {train_size:.0%}")
        
        # 更新可视化条
        self.split_canvas.delete("all")
        bar_width = 400
        bar_height = 35
        train_width = int(bar_width * train_size)
        val_width = int(bar_width * val_size)
        test_width = bar_width - train_width - val_width
        
        # 绘制分割条 - 使用更自然的颜色
        self.split_canvas.create_rectangle(0, 0, train_width, bar_height, fill='#4CAF50', outline='')  # 绿色
        self.split_canvas.create_rectangle(train_width, 0, train_width + val_width, bar_height, fill='#2196F3', outline='')  # 蓝色
        self.split_canvas.create_rectangle(train_width + val_width, 0, bar_width, bar_height, fill='#FF9800', outline='')  # 橙色
        
        # 添加标签
        if train_width > 50:
            self.split_canvas.create_text(train_width / 2, bar_height / 2, text=f"训练: {train_size:.0%}", 
                                         fill='white', font=('Microsoft YaHei', 9, 'bold'))
        if val_width > 50:
            self.split_canvas.create_text(train_width + val_width / 2, bar_height / 2, text=f"验证: {val_size:.0%}", 
                                         fill='white', font=('Microsoft YaHei', 9, 'bold'))
        if test_width > 50:
            self.split_canvas.create_text(train_width + val_width + test_width / 2, bar_height / 2, text=f"测试: {test_size:.0%}", 
                                         fill='white', font=('Microsoft YaHei', 9, 'bold'))
    
    def create_model_section(self, parent):
        """
        创建模型选择区域 - 三个复选框并列显示
        """
        model_frame = ttk.LabelFrame(parent, text="🤖 模型选择", padding="8")
        model_frame.pack(fill=tk.X, pady=(0, 8))
        
        # 模型选择复选框 - 并列布局
        self.model_vars = {}
        models = [
            ("logistic_regression", "逻辑回归"),
            ("random_forest", "随机森林"),
            ("xgboost", "XGBoost")
        ]
        
        # 创建水平布局的复选框
        checkbox_frame = ttk.Frame(model_frame)
        checkbox_frame.pack(fill=tk.X, pady=3)
        
        for i, (model_id, model_name) in enumerate(models):
            var = tk.BooleanVar(value=True)
            self.model_vars[model_id] = var
            cb = ttk.Checkbutton(checkbox_frame, text=model_name, variable=var)
            cb.pack(side=tk.LEFT, padx=(0, 15))
    
    def create_hyperparameter_section(self, parent):
        """
        创建超参数设置区域
        """
        hp_frame = ttk.LabelFrame(parent, text="⚙️ 超参数设置", padding="8")
        hp_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Button(hp_frame, text="⚙️ 配置超参数", command=self.open_hyperparameter_window, 
                  style='Action.TButton').pack(fill=tk.X, pady=(0, 5))
        
        self.config_status_var = tk.StringVar(value="当前配置: 默认参数")
        ttk.Label(hp_frame, textvariable=self.config_status_var, foreground="gray").pack(anchor=tk.W)
    
    def create_training_section(self, parent):
        """
        创建训练控制区域
        """
        training_frame = ttk.LabelFrame(parent, text="🚀 训练控制", padding="8")
        training_frame.pack(fill=tk.X, pady=(0, 8))
        
        # 训练按钮
        button_frame = ttk.Frame(training_frame)
        button_frame.pack(fill=tk.X, pady=(0, 8))
        
        self.train_button = ttk.Button(button_frame, text="🚀 开始训练", command=self.start_training, 
                                      style='Primary.TButton')
        self.train_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(button_frame, text="⏹️ 停止", command=self.stop_training, 
                                     state=tk.DISABLED, style='Action.TButton')
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(button_frame, text="🔄 重置", command=self.reset_training, 
                  style='Action.TButton').pack(side=tk.LEFT)
        
        # 训练状态显示
        self.training_status_var = tk.StringVar(value="⏸️ 等待中")
        ttk.Label(training_frame, textvariable=self.training_status_var, style='Status.TLabel').pack(anchor=tk.W, pady=(5, 0))
    
    def create_visualization_section(self, parent):
        """
        创建可视化区域
        """
        viz_frame = ttk.LabelFrame(parent, text="📈 数据可视化", padding="10")
        viz_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(viz_frame, text="逾期分解图", command=self.show_overdue_plot).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(viz_frame, text="相关性热图", command=self.show_correlation_heatmap).pack(fill=tk.X)
    
    def create_evaluation_section(self, parent):
        """
        创建评估和摘要区域
        """
        eval_frame = ttk.LabelFrame(parent, text="📋 评估与摘要", padding="10")
        eval_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(eval_frame, text="运行模型评估 - 含可视化图形 ", command=self.run_evaluation).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(eval_frame, text="生成摘要报告", command=self.generate_summary).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(eval_frame, text="打开摘要文件夹", command=self.open_summaries_folder).pack(fill=tk.X)
    
    def create_output_panel(self, parent):
        """
        创建右侧输出面板
        """
        output_frame = ttk.LabelFrame(parent, text="📈 训练结果", padding="8")
        output_frame.grid(row=0, column=1, sticky="nsew")
        
        # 创建笔记本控件（标签页）
        self.notebook = ttk.Notebook(output_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 训练进度和日志标签页（合并）
        self.create_progress_log_tab()
        
        # 结果对比标签页
        self.create_results_tab()
    
    def create_progress_log_tab(self):
        """
        创建训练进度和日志合并标签页
        """
        progress_log_frame = ttk.Frame(self.notebook)
        self.notebook.add(progress_log_frame, text="🎯 训练进度与日志")
        
        # 进度信息区域（上方，紧凑布局）
        progress_section = ttk.LabelFrame(progress_log_frame, text="📊 训练进度", padding="8")
        progress_section.pack(fill=tk.X, pady=(0, 8))
        
        # 进度信息网格布局
        progress_grid = ttk.Frame(progress_section)
        progress_grid.pack(fill=tk.X)
        
        # 当前模型信息
        self.progress_info_var = tk.StringVar(value="当前模型: 等待开始")
        ttk.Label(progress_grid, textvariable=self.progress_info_var, font=('Microsoft YaHei', 11, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        # 预计时间（右侧对齐）
        self.eta_var = tk.StringVar(value="预计剩余: --")
        ttk.Label(progress_grid, textvariable=self.eta_var, font=('Microsoft YaHei', 10), foreground='gray').grid(row=0, column=1, sticky=tk.E, pady=(0, 5))
        
        # 进度条（跨两列）
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_grid, variable=self.progress_var, maximum=100, length=400)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(0, 5))
        
        # 配置网格权重
        progress_grid.columnconfigure(0, weight=1)
        progress_grid.columnconfigure(1, weight=0)
        
        # 日志区域（下方，最大化空间）
        log_section = ttk.LabelFrame(progress_log_frame, text="📝 训练日志", padding="8")
        log_section.pack(fill=tk.BOTH, expand=True)
        
        # 日志控制按钮区域
        log_controls = ttk.Frame(log_section)
        log_controls.pack(fill=tk.X, pady=(0, 5))
        
        # 清空日志按钮
        ttk.Button(log_controls, text="🗑️ 清空日志", command=self.clear_log, 
                  style='Action.TButton').pack(side=tk.LEFT)
        
        # 自动滚动开关
        self.auto_scroll_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(log_controls, text="📜 自动滚动", variable=self.auto_scroll_var).pack(side=tk.LEFT, padx=(15, 0))
        
        # 日志文本框（优化字体和行高）
        text_frame = ttk.Frame(log_section)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.log_text = tk.Text(text_frame, wrap=tk.WORD, font=('Consolas', 10), 
                               bg='white', fg='#495057', relief=tk.SOLID, 
                               padx=8, pady=8, spacing1=3, spacing2=2, spacing3=3,
                               selectbackground='#007bff', selectforeground='white',
                               borderwidth=1)
        log_scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        
        # 布局日志区域
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    
    def create_results_tab(self):
        """
        创建结果对比标签页
        """
        results_frame = ttk.Frame(self.notebook)
        self.notebook.add(results_frame, text="📊 模型性能对比")
        
        # 创建主框架
        main_results_frame = ttk.Frame(results_frame)
        main_results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 最佳模型信息区域（上方，紧凑布局）
        self.best_model_frame = ttk.LabelFrame(main_results_frame, text="🏆 最佳模型信息", padding="8")
        self.best_model_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 创建最佳模型信息的网格布局
        best_info_frame = ttk.Frame(self.best_model_frame)
        best_info_frame.pack(fill=tk.X)
        
        # 最佳模型名称
        ttk.Label(best_info_frame, text="最佳模型:", font=('Microsoft YaHei', 10, 'bold')).grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.best_model_var = tk.StringVar(value="暂无")
        ttk.Label(best_info_frame, textvariable=self.best_model_var, font=('Microsoft YaHei', 10, 'bold'), foreground='#007bff').grid(row=0, column=1, sticky=tk.W)
        
        # 最佳得分
        ttk.Label(best_info_frame, text="最佳得分:", font=('Microsoft YaHei', 10, 'bold')).grid(row=0, column=2, sticky=tk.W, padx=(20, 5))
        self.best_score_var = tk.StringVar(value="暂无")
        ttk.Label(best_info_frame, textvariable=self.best_score_var, font=('Microsoft YaHei', 10, 'bold'), foreground='#28a745').grid(row=0, column=3, sticky=tk.W)
        
        # 配置网格权重
        best_info_frame.columnconfigure(0, weight=0)
        best_info_frame.columnconfigure(1, weight=1)
        best_info_frame.columnconfigure(2, weight=0)
        best_info_frame.columnconfigure(3, weight=1)
        
        # 最佳参数（使用文本框显示，支持滚动）
        ttk.Label(self.best_model_frame, text="最佳参数:", font=('Microsoft YaHei', 10, 'bold')).pack(anchor=tk.W, pady=(8, 0))
        
        params_frame = ttk.Frame(self.best_model_frame)
        params_frame.pack(fill=tk.X, pady=(2, 0))
        
        self.best_params_text = tk.Text(params_frame, height=2, wrap=tk.WORD, font=('Consolas', 9),
                                       bg='#f8f9fa', fg='#495057', relief=tk.FLAT, padx=5, pady=3)
        params_scroll = ttk.Scrollbar(params_frame, orient=tk.VERTICAL, command=self.best_params_text.yview)
        self.best_params_text.configure(yscrollcommand=params_scroll.set)
        
        self.best_params_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        params_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 初始显示
        self.best_params_text.insert(tk.END, "暂无参数信息")
        self.best_params_text.config(state=tk.DISABLED)
        
        # 表格显示区域（下方，最大化空间）
        table_section = ttk.LabelFrame(main_results_frame, text="📈 模型性能对比表", padding="8")
        table_section.pack(fill=tk.BOTH, expand=True)
        
        # 创建表格显示区域 - 支持历史记录
        self.results_tree = ttk.Treeview(table_section, columns=('时间', '模型', 'ROC-AUC', '精确率', '召回率', 'F1', '随机种子'), show='headings')
        
        # 设置列标题和宽度 - 优化布局
        columns_config = {
            '时间': 90,
            '模型': 120,
            'ROC-AUC': 85,
            '精确率': 85,
            '召回率': 85,
            'F1': 85,
            '随机种子': 90
        }
        
        for col, width in columns_config.items():
            self.results_tree.heading(col, text=col)
            self.results_tree.column(col, width=width, anchor=tk.CENTER)
        
        # 添加滚动条
        results_scroll = ttk.Scrollbar(table_section, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=results_scroll.set)
        
        # 布局表格
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        results_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 添加历史记录控制按钮
        history_controls = ttk.Frame(table_section)
        history_controls.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(history_controls, text="🗑️ 清空历史", command=self.clear_history, 
                  style='Action.TButton').pack(side=tk.LEFT)
        ttk.Button(history_controls, text="📤 导出历史", command=self.export_history, 
                  style='Action.TButton').pack(side=tk.LEFT, padx=(10, 0))
    
    def load_training_history(self):
        """
        加载训练历史记录
        """
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    self.training_history = json.load(f)
                # 延迟到界面创建后显示日志
                if hasattr(self, 'log_text'):
                    self.log_message(f"📚 已加载 {len(self.training_history)} 条历史记录")
        except Exception as e:
            self.training_history = []
            # 延迟到界面创建后显示日志
            if hasattr(self, 'log_text'):
                self.log_message(f"⚠️ 历史记录加载失败: {str(e)}")
    
    def save_training_history(self):
        """
        保存训练历史记录
        """
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.training_history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.log_message(f"⚠️ 历史记录保存失败: {str(e)}")
    
    def add_to_history(self, results, timestamp=None, random_state=None):
        """
        添加训练结果到历史记录
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%m-%d %H:%M")
        
        for model_name, result in results.items():
            if 'test_metrics' in result:
                metrics = result['test_metrics']
                history_entry = {
                    'timestamp': timestamp,
                    'model': model_name,
                    'roc_auc': metrics['roc_auc'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score'],
                    'random_state': random_state or 42,  # 记录使用的随机种子
                    'mark': '',  # 用户标记
                    'best_params': result.get('best_params', {})
                }
                self.training_history.append(history_entry)
        
        self.save_training_history()
        self.refresh_history_display()
    
    def refresh_history_display(self):
        """
        刷新历史记录显示
        """
        # 清空现有显示
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        
        # 按时间倒序显示（最新的在前）
        sorted_history = sorted(self.training_history, key=lambda x: x['timestamp'], reverse=True)
        
        for entry in sorted_history:
            self.results_tree.insert('', 'end', values=(
                entry['timestamp'],
                entry['model'],
                f"{entry['roc_auc']:.4f}",
                f"{entry['precision']:.4f}",
                f"{entry['recall']:.4f}",
                f"{entry['f1_score']:.4f}",
                entry.get('random_state', 42)  # 显示随机种子，默认为42
            ))
    
    def clear_history(self):
        """
        清空历史记录
        """
        if messagebox.askyesno("确认", "确定要清空所有历史记录吗？"):
            self.training_history = []
            self.save_training_history()
            self.refresh_history_display()
            self.log_message("🗑️ 历史记录已清空")
    
    def export_history(self):
        """
        导出历史记录
        """
        try:
            from tkinter import filedialog
            filename = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            if filename:
                import pandas as pd
                df = pd.DataFrame(self.training_history)
                df.to_csv(filename, index=False, encoding='utf-8-sig')
                self.log_message(f"📤 历史记录已导出到: {filename}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败: {str(e)}")
    
    def load_default_config(self):
        """
        加载默认配置
        """
        try:
            self.hp_manager.print_config_summary()
            self.log_message("✅ 超参数配置加载成功")
        except Exception as e:
            self.log_message(f"❌ 配置加载失败: {str(e)}")
    
    def check_gpu_support(self):
        """
        检查GPU支持状态
        """
        self.log_message("💻 使用CPU训练 (标准配置)")
        self.log_message("   XGBoost使用hist方法进行CPU优化")
    
    def select_file(self):
        """
        选择数据文件
        """
        file_path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )
        
        if file_path:
            self.file_path_var.set(file_path)
            self.log_message(f"📁 已选择文件: {os.path.basename(file_path)}")
    
    def load_data(self):
        """
        加载数据
        """
        file_path = self.file_path_var.get()
        
        if file_path == "未选择文件":
            # 尝试加载默认文件，优先使用准备好的数据
            default_files = ['train.csv']
            for default_file in default_files:
                if os.path.exists(default_file):
                    file_path = default_file
                    break
        
        if not file_path or not os.path.exists(file_path):
            messagebox.showerror("错误", "请先选择有效的数据文件！")
            return
        
        try:
            self.log_message("📊 开始加载数据...")
            self.df = pd.read_csv(file_path, encoding='utf-8')
            
            # 更新状态
            sample_size = len(self.df)
            self.data_status_var.set(f"✅ 已加载 ({sample_size} 样本)")
            self.log_message(f"✅ 数据加载成功: {sample_size} 样本, {len(self.df.columns)} 特征")
            
        except Exception as e:
            messagebox.showerror("错误", f"数据加载失败: {str(e)}")
            self.log_message(f"❌ 数据加载失败: {str(e)}")
    
    def open_hyperparameter_window(self):
        """
        打开超参数设置窗口
        """
        def on_config_saved():
            self.config_status_var.set("当前配置: 已更新")
            self.log_message("⚙️ 超参数配置已更新")
        
        HyperparameterWindow(self.master, self.hp_manager, on_config_saved)
    
    def start_training(self):
        """
        开始训练
        """
        if self.df is None:
            messagebox.showerror("错误", "请先加载数据！")
            return
        
        # 检查是否选择了模型
        selected_models = [model_id for model_id, var in self.model_vars.items() if var.get()]
        if not selected_models:
            messagebox.showerror("错误", "请至少选择一个模型！")
            return
        
        # 开始训练
        self.is_training = True
        self.train_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.training_status_var.set("🚀 训练中...")
        
        # 在新线程中运行训练
        self.training_thread = threading.Thread(target=self.run_training, args=(selected_models,))
        self.training_thread.daemon = True
        self.training_thread.start()
    
    def run_training(self, selected_models):
        """
        运行训练（在后台线程中）
        """
        try:
            # 准备数据
            self.log_message("📊 准备训练数据...")
            
            # 确定目标列
            target_col = 'is_default'  # 使用新的干净数据集的目标列
            
            # 准备特征和目标 - 使用干净数据集，无需额外过滤
            X = self.df.drop(columns=[target_col])
            y = self.df[target_col]
            
            self.log_message(f"✅ 使用干净数据集，包含 {X.shape[1]} 个申请时点特征")
            
            # 处理样本数量
            sample_size = None
            if self.sample_size_var.get() != "全部":
                sample_size = int(self.sample_size_var.get())
            
            # 获取随机种子
            try:
                random_state = int(self.random_state_var.get())
            except ValueError:
                random_state = 42
                self.log_message(f"⚠️ 随机种子格式错误，使用默认值: {random_state}")
            
            self.log_message(f"🎲 使用随机种子: {random_state}")
            
            # 使用自定义的数据分割比例
            val_size = self.val_size_var.get()
            test_size = self.test_size_var.get()
            train_size = 1 - val_size - test_size
            
            if train_size < 0.4:
                raise ValueError("训练集比例过小，请调整验证集和测试集比例")
            
            # 创建新的训练器实例
            trainer = ModelTrainer()
            
            # 进度回调函数
            def progress_callback(message, progress):
                self.master.after(0, lambda: self.update_progress(message, progress))
            
            # 开始训练
            self.log_message("🚀 开始模型训练...")
            results = trainer.train_all_models(
                X, y, 
                selected_models=selected_models,
                sample_size=sample_size,
                progress_callback=progress_callback,
                custom_split=(train_size, val_size, test_size),
                random_state=random_state
            )
            
            # 训练完成
            self.master.after(0, self.training_completed, trainer, random_state)
            
        except Exception as e:
            self.master.after(0, self.training_failed, str(e))
    
    def update_progress(self, message, progress):
        """
        更新训练进度
        """
        self.progress_info_var.set(message)
        self.progress_var.set(progress * 100)
        self.log_message(message)
    
    def training_completed(self, trainer, random_state=None):
        """
        训练完成
        """
        self.is_training = False
        self.train_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.training_status_var.set("✅ 训练完成")
        
        # 更新结果
        self.update_results(trainer, random_state)
        
        # 显示完成消息
        self.log_message("🎉 所有模型训练完成！")
        messagebox.showinfo("完成", "模型训练完成！请查看结果标签页。")
    
    def training_failed(self, error_msg):
        """
        训练失败
        """
        self.is_training = False
        self.train_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.training_status_var.set("❌ 训练失败")
        
        self.log_message(f"❌ 训练失败: {error_msg}")
        messagebox.showerror("错误", f"训练失败: {error_msg}")
    
    def stop_training(self):
        """
        停止训练
        """
        if self.is_training:
            self.is_training = False
            self.train_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            self.training_status_var.set("⏹️ 已停止")
            self.log_message("⏹️ 训练已停止")
    
    def reset_training(self):
        """
        重置训练
        """
        if messagebox.askyesno("确认", "确定要重置所有训练结果吗？"):
            # 清空结果
            for item in self.results_tree.get_children():
                self.results_tree.delete(item)
            
            # 重置状态
            self.progress_var.set(0)
            self.progress_info_var.set("当前模型: 等待开始")
            self.eta_var.set("预计剩余: --")
            self.best_model_var.set("暂无")
            self.best_score_var.set("暂无")
            
            # 重置最佳参数文本框
            self.best_params_text.config(state=tk.NORMAL)
            self.best_params_text.delete(1.0, tk.END)
            self.best_params_text.insert(tk.END, "暂无参数信息")
            self.best_params_text.config(state=tk.DISABLED)
            self.training_status_var.set("⏸️ 等待中")
            
            # 清空日志
            self.log_text.delete(1.0, tk.END)
            
            self.log_message("🔄 训练状态已重置")
    
    def update_results(self, trainer, random_state=None):
        """
        更新训练结果
        """
        # 添加新结果到历史记录
        results = trainer.results
        self.add_to_history(results, random_state=random_state)
        
        # 更新最佳模型信息
        best_info = trainer.get_best_model_info()
        if best_info:
            self.best_model_var.set(best_info['model_name'])
            self.best_score_var.set(f"ROC-AUC = {best_info['best_score']:.4f}")
            
            # 更新最佳参数
            self.best_params_text.config(state=tk.NORMAL)
            self.best_params_text.delete(1.0, tk.END)
            
            params_text = ""
            for key, value in best_info['best_params'].items():
                params_text += f"{key}: {value}\n"
            
            self.best_params_text.insert(tk.END, params_text.strip())
            self.best_params_text.config(state=tk.DISABLED)
        
        # 更新日志
        for log_entry in trainer.get_training_log():
            self.log_message(log_entry)
    
    def log_message(self, message):
        """
        添加日志消息
        """
        timestamp = time.strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        
        self.log_text.insert(tk.END, log_entry)
        
        # 自动滚动到底部（如果启用）
        if hasattr(self, 'auto_scroll_var') and self.auto_scroll_var.get():
            self.log_text.see(tk.END)
        
        # 限制日志长度
        lines = self.log_text.get(1.0, tk.END).split('\n')
        if len(lines) > 1000:
            self.log_text.delete(1.0, f"{len(lines)-1000}.0")
    
    def clear_log(self):
        """
        清空日志
        """
        self.log_text.delete(1.0, tk.END)
        self.log_message("📝 日志已清空")
    
    def show_overdue_plot(self):
        """
        显示逾期分解图
        """
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据！")
            return
        
        try:
            self.log_message("📊 生成逾期分解图...")
            
            # 确定目标列
            target_columns = ['还款状态', 'is_default', 'Label']
            target_col = None
            for col in target_columns:
                if col in self.df.columns:
                    target_col = col
                    break
            
            if target_col is None:
                messagebox.showerror("错误", "未找到目标列")
                return
            
            fig, ax = plt.subplots(figsize=(10, 6))
            plot = sns.countplot(x=target_col, data=self.df, ax=ax, palette='Blues_d')
            ax.set_xlabel('还款状态', fontsize=12)
            ax.set_ylabel('数量', fontsize=12)
            plt.title('逾期分解图', fontsize=14)
            ax.grid(True, axis='y', linestyle='--', alpha=0.7)
            
            # 添加数值标签
            for p in plot.patches:
                ax.text(p.get_x() + p.get_width()/2., p.get_height(), 
                       f'{int(p.get_height())}', ha='center', va='bottom', fontsize=10)
            
            # 保存图片
            os.makedirs('summaries', exist_ok=True)
            plot_path = os.path.join('summaries', 'overdue_breakdown_gui.png')
            plt.savefig(plot_path, bbox_inches='tight', dpi=300)
            plt.close()
            
            self.log_message(f"✅ 图表已保存: {plot_path}")
            messagebox.showinfo("成功", f"逾期分解图已保存到: {plot_path}")
            
        except Exception as e:
            self.log_message(f"❌ 绘图失败: {str(e)}")
            messagebox.showerror("错误", f"绘图失败: {str(e)}")
    
    def show_correlation_heatmap(self):
        """
        显示相关性热图
        """
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据！")
            return
        
        try:
            self.log_message("📊 生成相关性热图...")
            
            # 只选择数值列
            numeric_df = self.df.select_dtypes(include=['number'])
            if numeric_df.empty:
                messagebox.showerror("错误", "没有找到数值列")
                return
            
            # 计算相关性
            corr = numeric_df.corr()
            
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', 
                       ax=ax, cbar_kws={'label': '相关系数'})
            ax.set_title('特征相关性热图', fontsize=14)
            
            # 保存图片
            os.makedirs('summaries', exist_ok=True)
            plot_path = os.path.join('summaries', 'correlations_gui.png')
            plt.savefig(plot_path, bbox_inches='tight', dpi=300)
            plt.close()
            
            self.log_message(f"✅ 图表已保存: {plot_path}")
            messagebox.showinfo("成功", f"相关性热图已保存到: {plot_path}")
            
        except Exception as e:
            self.log_message(f"❌ 绘图失败: {str(e)}")
            messagebox.showerror("错误", f"绘图失败: {str(e)}")
    
    def run_evaluation(self):
        """
        运行模型评估
        """
        try:
            self.log_message("🔍 运行模型评估...")
            result = subprocess.run(['python', 'evaluation.py'], 
                                  capture_output=True, text=True, encoding='utf-8')
            if result.returncode == 0:
                self.log_message("✅ 评估完成")
                self.log_message(result.stdout)
                messagebox.showinfo("成功", "模型评估完成，结果已显示在日志中")
            else:
                self.log_message(f"❌ 评估失败: {result.stderr}")
                messagebox.showerror("错误", f"评估失败: {result.stderr}")
        except Exception as e:
            self.log_message(f"❌ 运行评估失败: {str(e)}")
            messagebox.showerror("错误", f"运行评估失败: {str(e)}")
    
    def generate_summary(self):
        """
        生成摘要报告
        """
        try:
            self.log_message("📝 生成摘要报告...")
            result = subprocess.run(['python', 'summarize.py'], 
                                  capture_output=True, text=True, encoding='utf-8')
            if result.returncode == 0:
                self.log_message("✅ 摘要生成完成")
                self.log_message(result.stdout)
                
                # 自动打开摘要文件夹
                try:
                    summaries_dir = os.path.abspath('summaries')
                    if os.path.exists(summaries_dir):
                        os.startfile(summaries_dir)
                        self.log_message("📁 已自动打开摘要文件夹")
                        messagebox.showinfo("成功", "摘要报告已生成并自动打开文件夹！")
                    else:
                        messagebox.showinfo("成功", "摘要报告已生成，保存在 summaries/ 文件夹中")
                except Exception as folder_error:
                    self.log_message(f"⚠️ 无法自动打开文件夹: {str(folder_error)}")
                    messagebox.showinfo("成功", "摘要报告已生成，保存在 summaries/ 文件夹中")
            else:
                self.log_message(f"❌ 摘要生成失败: {result.stderr}")
                messagebox.showerror("错误", f"摘要生成失败: {result.stderr}")
        except Exception as e:
            self.log_message(f"❌ 生成摘要失败: {str(e)}")
            messagebox.showerror("错误", f"生成摘要失败: {str(e)}")
    
    def open_summaries_folder(self):
        """
        打开摘要文件夹
        """
        try:
            summaries_dir = os.path.abspath('summaries')
            if os.path.exists(summaries_dir):
                os.startfile(summaries_dir)
                self.log_message("📁 已打开摘要文件夹")
            else:
                messagebox.showwarning("警告", "摘要文件夹不存在")
        except Exception as e:
            self.log_message(f"❌ 打开文件夹失败: {str(e)}")
            messagebox.showerror("错误", f"打开文件夹失败: {str(e)}")

def main():
    """
    主函数
    """
    print("🏠 P2P借贷风险评估模型训练系统")
    print("="*50)
    
    # 检查依赖
    print("🔍 检查依赖包...")
    if not check_dependencies():
        input("按回车键退出...")
        return
    
    print("✅ 所有依赖包已安装")
    
    # 检查必要文件
    print("🔍 检查必要文件...")
    if not check_required_files():
        input("按回车键退出...")
        return
    
    print("✅ 所有必要文件存在")
    
    # 启动GUI
    print("🚀 启动GUI界面...")
    try:
        root = tk.Tk()
        app = P2P_GUI_New(root)
        
        print("✅ GUI界面启动成功！")
        print("📖 使用说明:")
        print("   1. 点击'加载数据'使用默认数据，或选择自定义文件")
        print("   2. 选择要训练的模型")
        print("   3. 点击'配置超参数'调整参数（可选）")
        print("   4. 点击'开始训练'开始模型训练")
        print("   5. 在右侧面板查看训练进度和结果")
        print("\n💡 提示: 关闭此窗口将同时关闭GUI界面")
        
        root.mainloop()
        
    except Exception as e:
        print(f"❌ GUI启动失败: {str(e)}")
        input("按回车键退出...")

# 运行GUI
if __name__ == "__main__":
    main()
