# model_trainer.py
# 模型训练模块 - 用于执行超参数调优和模型训练

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from hyperparameter_manager import HyperparameterManager
import time
import joblib
import os
import warnings

# 使用CPU训练（标准配置）
print("💻 使用CPU训练 (标准配置)")

# 抑制常见的警告信息
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*ConvergenceWarning.*')
warnings.filterwarnings('ignore', message='.*Liblinear failed to converge.*')

class ModelTrainer:
    """
    模型训练器
    用于执行超参数调优和模型训练
    """
    
    def __init__(self, config_path='hyperparameters.yaml'):
        """
        初始化模型训练器
        
        参数:
        config_path: 配置文件路径
        """
        self.hp_manager = HyperparameterManager(config_path)
        self.models = {}
        self.results = {}
        self.best_models = {}
        self.training_log = []
    
    def prepare_data(self, X, y, sample_size=None, custom_split=None, random_state=42):
        """
        准备训练数据
        根据配置文件分割数据
        
        参数:
        X: 特征数据
        y: 目标变量
        sample_size: 样本数量限制，None表示使用全部数据
        custom_split: 自定义分割比例 (train_size, val_size, test_size)
        random_state: 随机种子，用于可复现性
        
        返回:
        分割后的数据集
        """
        # 数据预处理：只保留数值列
        print("🔧 开始数据预处理...")
        
        # 移除非数值列
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        non_numeric_columns = X.select_dtypes(exclude=[np.number]).columns
        
        if len(non_numeric_columns) > 0:
            print(f"📋 移除非数值列: {list(non_numeric_columns)}")
            X = X[numeric_columns]
        
        # 处理缺失值
        X = X.fillna(X.median())
        
        print(f"✅ 数据预处理完成: {X.shape[1]} 个数值特征")
        
        # 如果指定了样本数量，则进行采样
        if sample_size is not None and len(X) > sample_size:
            indices = np.random.choice(len(X), sample_size, replace=False)
            X = X.iloc[indices]
            y = y.iloc[indices]
            print(f"📊 已采样 {sample_size} 个样本")
        
        # 获取数据分割参数
        if custom_split is not None:
            train_size, val_size, test_size = custom_split
            # 第一次分割：分离出测试集
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, 
                test_size=test_size,
                random_state=random_state,
                stratify=y  # 保持类别比例
            )
            
            # 第二次分割：分离出训练集和验证集
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size/(1-test_size),
                random_state=random_state,
                stratify=y_temp  # 保持类别比例
            )
        else:
            split_params = self.hp_manager.get_data_split_params()
            
            # 第一次分割：分离出测试集
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, 
                test_size=split_params['test_ratio'],
                random_state=split_params['random_state'],
                stratify=y  # 保持类别比例
            )
            
            # 第二次分割：分离出训练集和验证集
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=split_params['val_ratio']/(1-split_params['test_ratio']),
                random_state=split_params['random_state'],
                stratify=y_temp  # 保持类别比例
            )
        
        print(f"📊 数据分割完成:")
        print(f"   训练集: {X_train.shape[0]} 样本")
        print(f"   验证集: {X_val.shape[0]} 样本")
        print(f"   测试集: {X_test.shape[0]} 样本")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, model_name, X_train, y_train, progress_callback=None):
        """
        训练指定模型
        
        参数:
        model_name: 模型名称
        X_train: 训练特征
        y_train: 训练目标
        progress_callback: 进度回调函数
        
        返回:
        训练好的模型
        """
        print(f"\n🚀 开始训练 {model_name} 模型...")
        start_time = time.time()
        
        # 记录训练开始
        self.training_log.append(f"[{time.strftime('%H:%M:%S')}] 开始训练 {model_name} 模型")
        
        # 创建网格搜索对象
        grid_search = self.hp_manager.create_grid_search(model_name)
        
        # 执行网格搜索
        grid_search.fit(X_train, y_train)
        
        # 记录训练时间
        training_time = time.time() - start_time
        
        # 保存结果
        self.models[model_name] = grid_search
        self.results[model_name] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'training_time': training_time
        }
        
        # 记录训练完成
        self.training_log.append(f"[{time.strftime('%H:%M:%S')}] {model_name} 训练完成，最佳得分: {grid_search.best_score_:.4f}")
        
        print(f"✅ {model_name} 训练完成!")
        print(f"   最佳参数: {grid_search.best_params_}")
        print(f"   最佳得分: {grid_search.best_score_:.4f}")
        print(f"   训练时间: {training_time:.2f}秒")
        
        return grid_search
    
    def evaluate_model(self, model_name, X_test, y_test):
        """
        评估模型性能
        
        参数:
        model_name: 模型名称
        X_test: 测试特征
        y_test: 测试目标
        
        返回:
        评估结果字典
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 尚未训练")
        
        model = self.models[model_name]
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # 计算各种评估指标
        evaluation_results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # 保存评估结果
        self.results[model_name]['test_metrics'] = evaluation_results
        
        print(f"\n📈 {model_name} 测试集评估结果:")
        for metric, value in evaluation_results.items():
            print(f"   {metric}: {value:.4f}")
        
        return evaluation_results
    
    def train_all_models(self, X, y, selected_models=None, sample_size=None, progress_callback=None, custom_split=None, random_state=42):
        """
        训练所有模型
        
        参数:
        X: 特征数据
        y: 目标变量
        selected_models: 要训练的模型列表，None表示训练所有模型
        sample_size: 样本数量限制
        progress_callback: 进度回调函数
        custom_split: 自定义数据分割比例
        random_state: 随机种子
        
        返回:
        训练结果
        """
        # 准备数据
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data(X, y, sample_size, custom_split, random_state)
        
        # 确定要训练的模型
        if selected_models is None:
            model_names = ['logistic_regression', 'random_forest', 'xgboost']
        else:
            model_names = selected_models
        
        total_models = len(model_names)
        
        for i, model_name in enumerate(model_names):
            try:
                # 更新进度
                if progress_callback:
                    progress_callback(f"训练 {model_name} ({i+1}/{total_models})", (i+1)/total_models)
                
                # 训练模型
                self.train_model(model_name, X_train, y_train, progress_callback)
                
                # 评估模型
                self.evaluate_model(model_name, X_test, y_test)
                
            except Exception as e:
                print(f"❌ 训练 {model_name} 时出错: {e}")
                self.training_log.append(f"[{time.strftime('%H:%M:%S')}] {model_name} 训练失败: {str(e)}")
                continue
        
        # 保存最佳模型
        self.save_best_models()
        
        # 记录训练完成
        self.training_log.append(f"[{time.strftime('%H:%M:%S')}] 所有模型训练完成！")
        
        return self.results
    
    def save_best_models(self):
        """
        保存最佳模型
        将每个模型的最佳版本保存到文件
        """
        os.makedirs('models', exist_ok=True)
        for model_name, model in self.models.items():
            filename = f"models/best_{model_name}.pkl"
            joblib.dump(model.best_estimator_, filename)
            print(f"💾 已保存最佳模型: {filename}")
    
    def compare_models(self):
        """
        比较所有模型的性能
        生成性能对比报告
        """
        if not self.results:
            print("❌ 没有可比较的模型结果")
            return None
        
        print("\n" + "="*60)
        print("🏆 模型性能对比")
        print("="*60)
        
        # 创建对比表格
        comparison_data = []
        for model_name, result in self.results.items():
            if 'test_metrics' in result:
                row = {'模型': model_name}
                row.update(result['test_metrics'])
                row['训练时间(秒)'] = result['training_time']
                comparison_data.append(row)
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            print(comparison_df.to_string(index=False, float_format='%.4f'))
            
            # 找出最佳模型
            best_model = comparison_df.loc[comparison_df['roc_auc'].idxmax()]
            print(f"\n🥇 最佳模型: {best_model['模型']} (ROC-AUC: {best_model['roc_auc']:.4f})")
            
            return comparison_df
        
        print("="*60)
        return None
    
    def plot_results(self):
        """
        绘制模型性能对比图
        """
        if not self.results:
            print("❌ 没有可绘制的模型结果")
            return
        
        # 准备数据
        model_names = []
        roc_auc_scores = []
        
        for model_name, result in self.results.items():
            if 'test_metrics' in result:
                model_names.append(model_name)
                roc_auc_scores.append(result['test_metrics']['roc_auc'])
        
        if not model_names:
            return
        
        # 绘制柱状图
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, roc_auc_scores, color=['skyblue', 'lightgreen', 'lightcoral'])
        
        # 添加数值标签
        for bar, score in zip(bars, roc_auc_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.4f}', ha='center', va='bottom')
        
        plt.title('模型性能对比 (ROC-AUC)', fontsize=16, fontweight='bold')
        plt.xlabel('模型', fontsize=12)
        plt.ylabel('ROC-AUC 分数', fontsize=12)
        plt.ylim(0, 1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        os.makedirs('summaries', exist_ok=True)
        plt.savefig('summaries/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("📊 性能对比图已保存为: summaries/model_comparison.png")
    
    def get_training_log(self):
        """
        获取训练日志
        
        返回:
        训练日志列表
        """
        return self.training_log
    
    def get_best_model_info(self):
        """
        获取最佳模型信息
        
        返回:
        最佳模型信息字典
        """
        if not self.results:
            return None
        
        best_model_name = None
        best_score = -1
        
        for model_name, result in self.results.items():
            if 'test_metrics' in result and result['test_metrics']['roc_auc'] > best_score:
                best_score = result['test_metrics']['roc_auc']
                best_model_name = model_name
        
        if best_model_name:
            return {
                'model_name': best_model_name,
                'best_params': self.results[best_model_name]['best_params'],
                'best_score': best_score,
                'all_metrics': self.results[best_model_name]['test_metrics']
            }
        
        return None
