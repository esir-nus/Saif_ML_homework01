# test_fixed_system.py
# 测试修复后的系统

import pandas as pd
import numpy as np
from model_trainer import ModelTrainer

def test_fixed_system():
    """
    测试修复后的系统
    """
    print("🧪 测试修复后的系统...")
    
    try:
        # 加载准备好的数据
        print("📊 加载准备好的数据...")
        df = pd.read_csv('training_data_ready.csv')
        print(f"✅ 数据加载成功: {df.shape}")
        
        # 检查目标列
        target_columns = ['还款状态', 'is_default', 'Label']
        target_col = None
        for col in target_columns:
            if col in df.columns:
                target_col = col
                break
        
        if target_col is None:
            print("❌ 未找到目标列")
            return False
        
        print(f"✅ 找到目标列: {target_col}")
        print(f"   违约率: {df[target_col].mean():.2%}")
        
        # 准备数据
        X = df.drop(columns=[target_col])
        y = df[target_col].apply(lambda x: 1 if x > 0 else 0)
        
        print(f"✅ 特征数据: {X.shape}")
        print(f"✅ 目标数据: {y.shape}")
        
        # 检查数据类型
        print("🔍 检查数据类型...")
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
        
        print(f"   数值列: {len(numeric_cols)} 个")
        print(f"   非数值列: {len(non_numeric_cols)} 个")
        
        if len(non_numeric_cols) > 0:
            print(f"   非数值列: {list(non_numeric_cols)}")
        
        # 测试模型训练
        print("🚀 测试模型训练...")
        trainer = ModelTrainer()
        
        # 使用小样本测试
        X_sample = X.sample(1000, random_state=42)
        y_sample = y[X_sample.index]
        
        print("📊 开始训练逻辑回归模型...")
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(X_sample, y_sample)
        
        # 训练模型
        trainer.train_model('logistic_regression', X_train, y_train)
        trainer.evaluate_model('logistic_regression', X_test, y_test)
        
        # 显示结果
        results = trainer.results['logistic_regression']
        print(f"✅ 训练成功!")
        print(f"   最佳参数: {results['best_params']}")
        print(f"   最佳得分: {results['best_score']:.4f}")
        print(f"   测试ROC-AUC: {results['test_metrics']['roc_auc']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_fixed_system()
    if success:
        print("\n🎉 系统修复成功！可以正常使用了。")
    else:
        print("\n❌ 系统仍有问题，需要进一步修复。")
