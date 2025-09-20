# test_system.py
# 系统测试脚本 - 验证超参数管理和模型训练功能

import pandas as pd
import numpy as np
from hyperparameter_manager import HyperparameterManager
from model_trainer import ModelTrainer
import os

def create_test_data():
    """
    创建测试数据
    """
    print("📊 创建测试数据...")
    
    # 生成模拟的P2P借贷数据
    np.random.seed(42)
    n_samples = 1000
    
    # 特征数据
    data = {
        '借款金额': np.random.normal(50000, 20000, n_samples),
        '年收入': np.random.normal(80000, 30000, n_samples),
        '工作年限': np.random.randint(1, 20, n_samples),
        '信用评级': np.random.randint(1, 7, n_samples),
        '历史逾期次数': np.random.poisson(0.5, n_samples),
        '债务收入比': np.random.uniform(0.1, 0.8, n_samples),
        '年龄': np.random.randint(22, 65, n_samples),
        '教育程度': np.random.randint(1, 5, n_samples)
    }
    
    # 创建目标变量（基于特征的逻辑关系）
    risk_score = (
        -0.00001 * data['借款金额'] +
        0.00002 * data['年收入'] +
        -0.1 * data['工作年限'] +
        -0.2 * data['信用评级'] +
        0.5 * data['历史逾期次数'] +
        2.0 * data['债务收入比'] +
        -0.01 * data['年龄'] +
        -0.1 * data['教育程度'] +
        np.random.normal(0, 0.5, n_samples)
    )
    
    # 转换为二分类标签
    data['is_default'] = (risk_score > 0).astype(int)
    
    df = pd.DataFrame(data)
    print(f"✅ 测试数据创建完成: {df.shape}")
    print(f"   违约率: {df['is_default'].mean():.2%}")
    
    return df

def test_hyperparameter_manager():
    """
    测试超参数管理器
    """
    print("\n" + "="*50)
    print("🧪 测试超参数管理器")
    print("="*50)
    
    try:
        # 创建管理器实例
        hp_manager = HyperparameterManager()
        
        # 测试配置加载
        print("✅ 配置文件加载成功")
        
        # 测试参数获取
        data_split = hp_manager.get_data_split_params()
        print(f"✅ 数据分割参数: {data_split}")
        
        # 测试模型参数获取
        for model in ['logistic_regression', 'random_forest', 'xgboost']:
            params = hp_manager.get_model_params(model)
            print(f"✅ {model} 参数: {len(params)} 个参数")
        
        # 测试网格搜索创建
        for model in ['logistic_regression', 'random_forest', 'xgboost']:
            grid_search = hp_manager.create_grid_search(model)
            print(f"✅ {model} 网格搜索对象创建成功")
        
        # 打印配置摘要
        hp_manager.print_config_summary()
        
        return True
        
    except Exception as e:
        print(f"❌ 超参数管理器测试失败: {str(e)}")
        return False

def test_model_trainer():
    """
    测试模型训练器
    """
    print("\n" + "="*50)
    print("🧪 测试模型训练器")
    print("="*50)
    
    try:
        # 创建测试数据
        df = create_test_data()
        
        # 准备特征和目标
        X = df.drop('is_default', axis=1)
        y = df['is_default']
        
        # 创建训练器
        trainer = ModelTrainer()
        
        # 测试数据准备
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(X, y, sample_size=500)
        print("✅ 数据准备成功")
        
        # 测试单个模型训练
        print("\n🚀 测试逻辑回归训练...")
        trainer.train_model('logistic_regression', X_train, y_train)
        trainer.evaluate_model('logistic_regression', X_test, y_test)
        
        # 测试模型比较
        comparison_df = trainer.compare_models()
        if comparison_df is not None:
            print("✅ 模型比较成功")
        
        # 测试最佳模型信息
        best_info = trainer.get_best_model_info()
        if best_info:
            print(f"✅ 最佳模型: {best_info['model_name']}")
        
        return True
        
    except Exception as e:
        print(f"❌ 模型训练器测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_full_training():
    """
    测试完整训练流程
    """
    print("\n" + "="*50)
    print("🧪 测试完整训练流程")
    print("="*50)
    
    try:
        # 创建测试数据
        df = create_test_data()
        
        # 准备特征和目标
        X = df.drop('is_default', axis=1)
        y = df['is_default']
        
        # 创建训练器
        trainer = ModelTrainer()
        
        # 运行完整训练
        print("🚀 开始完整训练流程...")
        results = trainer.train_all_models(
            X, y, 
            selected_models=['logistic_regression', 'random_forest'],
            sample_size=500
        )
        
        # 检查结果
        if results:
            print("✅ 完整训练流程成功")
            print(f"   训练了 {len(results)} 个模型")
            
            # 显示结果
            trainer.compare_models()
            
            return True
        else:
            print("❌ 训练结果为空")
            return False
        
    except Exception as e:
        print(f"❌ 完整训练流程测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """
    主测试函数
    """
    print("🧪 开始系统测试")
    print("="*60)
    
    # 测试结果
    test_results = []
    
    # 测试超参数管理器
    test_results.append(("超参数管理器", test_hyperparameter_manager()))
    
    # 测试模型训练器
    test_results.append(("模型训练器", test_model_trainer()))
    
    # 测试完整训练流程
    test_results.append(("完整训练流程", test_full_training()))
    
    # 显示测试结果
    print("\n" + "="*60)
    print("📋 测试结果汇总")
    print("="*60)
    
    all_passed = True
    for test_name, result in test_results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print("="*60)
    if all_passed:
        print("🎉 所有测试通过！系统运行正常。")
    else:
        print("⚠️ 部分测试失败，请检查错误信息。")
    
    return all_passed

if __name__ == "__main__":
    main()
