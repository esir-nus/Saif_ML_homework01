# hyperparameter_manager.py
# 超参数管理模块 - 用于加载和管理模型训练参数

import yaml
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import logging

class HyperparameterManager:
    """
    超参数管理器
    用于加载、管理和应用超参数配置
    """
    
    def __init__(self, config_path='hyperparameters.yaml'):
        """
        初始化超参数管理器
        
        参数:
        config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = None
        self.load_config()
    
    def load_config(self):
        """
        加载配置文件
        从YAML文件中读取所有超参数设置
        """
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                self.config = yaml.safe_load(file)
            print(f"✅ 成功加载配置文件: {self.config_path}")
        except FileNotFoundError:
            print(f"❌ 配置文件未找到: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            print(f"❌ 配置文件格式错误: {e}")
            raise
    
    def get_data_split_params(self):
        """
        获取数据分割参数
        
        返回:
        数据分割参数字典
        """
        return self.config['data_split']
    
    def get_model_params(self, model_name):
        """
        获取指定模型的超参数
        
        参数:
        model_name: 模型名称 ('logistic_regression', 'random_forest', 'xgboost')
        
        返回:
        模型超参数字典
        """
        if model_name not in self.config:
            raise ValueError(f"模型 {model_name} 的配置未找到")
        return self.config[model_name]
    
    def get_cv_params(self):
        """
        获取交叉验证参数
        
        返回:
        交叉验证参数字典
        """
        return self.config['cross_validation']
    
    def get_dual_evaluation(self):
        """
        获取双重评估设置
        
        返回:
        是否启用双重评估
        """
        return self.config.get('dual_evaluation', False)
    
    def get_evaluation_metrics(self):
        """
        获取评估指标列表
        
        返回:
        评估指标列表
        """
        return self.config['evaluation_metrics']
    
    def create_grid_search(self, model_name):
        """
        创建网格搜索对象
        
        参数:
        model_name: 模型名称
        
        返回:
        GridSearchCV对象
        """
        # 获取模型参数
        model_params = self.get_model_params(model_name)
        cv_params = self.get_cv_params()
        
        # 根据模型名称创建对应的模型
        if model_name == 'logistic_regression':
            model = LogisticRegression()
        elif model_name == 'random_forest':
            model = RandomForestClassifier()
        elif model_name == 'xgboost':
            model = XGBClassifier()
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        # 创建网格搜索对象
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=model_params,
            cv=cv_params['cv_folds'],
            scoring=cv_params['scoring'],
            n_jobs=cv_params['n_jobs'],
            verbose=1  # 显示训练进度
        )
        
        print(f"✅ 成功创建 {model_name} 的网格搜索对象")
        return grid_search
    
    def print_config_summary(self):
        """
        打印配置摘要
        显示所有配置的主要信息
        """
        print("\n" + "="*50)
        print("📋 超参数配置摘要")
        print("="*50)
        
        # 数据分割信息
        data_split = self.get_data_split_params()
        print(f"📊 数据分割: 训练集{data_split['train_ratio']*100}% | "
              f"验证集{data_split['val_ratio']*100}% | "
              f"测试集{data_split['test_ratio']*100}%")
        
        # 交叉验证信息
        cv_params = self.get_cv_params()
        dual_eval = self.get_dual_evaluation()
        if dual_eval:
            print(f"🔄 交叉验证: {cv_params['cv_folds']}折 | "
                  f"评估指标: {cv_params['scoring']} + F1-Score (双重标准)")
        else:
            print(f"🔄 交叉验证: {cv_params['cv_folds']}折 | "
                  f"评估指标: {cv_params['scoring']}")
        
        # 模型参数信息
        models = ['logistic_regression', 'random_forest', 'xgboost']
        for model in models:
            params = self.get_model_params(model)
            param_count = 1
            for key, value in params.items():
                if isinstance(value, list):
                    param_count *= len(value)
            print(f"🤖 {model}: {param_count}个参数组合")
        
        # 评估指标
        metrics = self.get_evaluation_metrics()
        print(f"📈 评估指标: {', '.join(metrics)}")
        
        print("="*50)
    
    def update_model_params(self, model_name, new_params):
        """
        更新指定模型的参数
        
        参数:
        model_name: 模型名称
        new_params: 新的参数字典
        """
        if model_name not in self.config:
            raise ValueError(f"模型 {model_name} 的配置未找到")
        
        self.config[model_name].update(new_params)
        print(f"✅ 已更新 {model_name} 的参数")
    
    def save_config(self, save_path=None):
        """
        保存配置到文件
        
        参数:
        save_path: 保存路径，如果为None则使用原路径
        """
        if save_path is None:
            save_path = self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as file:
            yaml.dump(self.config, file, default_flow_style=False, allow_unicode=True)
        print(f"✅ 配置已保存到: {save_path}")
    
    def get_simple_params(self, model_name):
        """
        获取简化版参数（用于GUI显示）
        
        参数:
        model_name: 模型名称
        
        返回:
        简化的参数字典
        """
        full_params = self.get_model_params(model_name)
        simple_params = {}
        
        # 只保留最重要的参数
        if model_name == 'logistic_regression':
            simple_params = {
                'C': full_params.get('C', [0.1, 1.0, 10.0]),
                'penalty': full_params.get('penalty', ['l1', 'l2'])
            }
        elif model_name == 'random_forest':
            simple_params = {
                'n_estimators': full_params.get('n_estimators', [100, 200, 300]),
                'max_depth': full_params.get('max_depth', [5, 10, 15])
            }
        elif model_name == 'xgboost':
            simple_params = {
                'learning_rate': full_params.get('learning_rate', [0.01, 0.1, 0.2]),
                'max_depth': full_params.get('max_depth', [3, 5, 7]),
                'n_estimators': full_params.get('n_estimators', [100, 200, 300])
            }
        
        return simple_params
