# P2P 借贷风险评估模型训练系统 / P2P Lending Risk Assessment System

本系统是一个完整的P2P借贷风险评估解决方案，集成了数据预处理、超参数调优、模型训练、评估和可视化功能。系统采用现代化的GUI界面，支持多种机器学习算法，并提供完整的模型管理功能。

This system provides a comprehensive P2P lending risk assessment solution with data preprocessing, hyperparameter tuning, model training, evaluation, and visualization capabilities.

## 🚀 快速开始 / Quick Start

### 1) 环境准备 / Environment Setup

#### 方法一：使用requirements.txt（推荐）
```bash
# 激活conda环境
conda activate ML_p2p

# 安装所有依赖包
pip install -r requirements.txt
```

#### 方法二：手动安装
```bash
# 激活conda环境
conda activate ML_p2p

# 逐个安装依赖包
pip install pandas numpy scikit-learn xgboost matplotlib seaborn pyyaml joblib
```

#### 方法三：创建新的conda环境
```bash
# 创建新环境
conda create -n p2p_ml python=3.9

# 激活环境
conda activate p2p_ml

# 安装依赖
pip install -r requirements.txt
```

### 2) 一键启动 / One-Click Launch
```bash
python gui.py
```
系统会自动检查依赖包和必要文件，然后启动图形界面。

### 3) 使用流程 / Usage Workflow
1. **数据管理**：点击"加载数据"使用默认数据，或选择自定义CSV文件
2. **样本设置**：选择样本数量（默认10000，避免内存问题）
3. **数据分割**：使用滑块调整训练/验证/测试集比例
4. **模型选择**：选择要训练的模型（逻辑回归、随机森林、XGBoost）
5. **超参数配置**：点击"配置超参数"调整模型参数（可选）
6. **开始训练**：点击"开始训练"进行模型训练和评估
7. **查看结果**：在右侧面板查看训练进度、模型性能和可视化结果

### 4) 高级功能 / Advanced Features
- **数据可视化**：生成逾期分解图和相关性热图
- **模型评估**：运行完整的模型评估流程
- **摘要生成**：自动生成训练报告并打开结果文件夹
- **超参数调优**：支持网格搜索和交叉验证

## 📁 项目结构 / Project Structure

### 核心文件 / Core Files
- `gui.py` - **主程序入口**：完整的GUI界面，集成所有功能
- `requirements.txt` - 依赖包管理文件
- `hyperparameters.yaml` - 超参数配置文件
- `hyperparameter_manager.py` - 超参数管理模块
- `model_trainer.py` - 模型训练和评估框架
- `fix_data.py` - 数据预处理脚本

### 数据文件 / Data Files
- `training_data_ready.csv` - 预处理完成的训练数据（推荐使用）
- `cleaned_LC.csv` - 清洗后的基础数据
- `engineered_df_clean.csv` - 无泄露特征数据集
- `P2P_PPDAI_DATA/` - 原始数据目录

### 评估和可视化 / Evaluation & Visualization
- `evaluation.py` - 模型评估脚本（含泄露诊断）
- `summarize.py` - 摘要生成脚本
- `summaries/` - 输出目录（图表、报告、日志）

### 辅助脚本 / Utility Scripts
- `feature_engineering_clean.py` - 特征工程脚本
- `exploratory.py` - 数据探索脚本
- `log.md` - 开发日志和重要变更记录

## 🎯 系统特性 / System Features

### 超参数管理 / Hyperparameter Management
- **集中配置**：YAML格式的超参数配置文件
- **网格搜索**：自动化的超参数调优
- **交叉验证**：5折交叉验证确保模型稳定性
- **支持模型**：逻辑回归、随机森林、XGBoost
- **GPU加速**：XGBoost支持GPU训练（3-5倍速度提升）

### 数据处理 / Data Processing
- **自动清洗**：识别和移除非数值列
- **缺失值处理**：智能填充缺失数据
- **样本限制**：避免大数据集内存溢出
- **数据分割**：可视化调整训练/验证/测试比例

### 模型训练 / Model Training
- **多模型支持**：同时训练多个模型并对比性能
- **实时进度**：训练进度条和状态显示
- **结果对比**：模型性能对比表格
- **最佳模型**：自动识别和保存最佳模型
- **智能加速**：XGBoost GPU加速，其他模型CPU优化

### 可视化分析 / Visualization
- **逾期分解图**：目标变量分布可视化
- **相关性热图**：特征相关性分析
- **ROC曲线**：模型性能评估
- **混淆矩阵**：分类结果详细分析

## 🔧 技术架构 / Technical Architecture

### 前端界面 / Frontend
- **GUI框架**：基于tkinter的现代化界面
- **多标签页**：训练进度、结果对比、训练日志
- **实时更新**：动态显示训练状态和结果
- **用户友好**：中文界面和详细提示

### 后端处理 / Backend
- **模块化设计**：清晰的代码结构和职责分离
- **异步训练**：多线程处理避免界面卡顿
- **错误处理**：完善的异常捕获和用户提示
- **配置管理**：灵活的配置文件和参数管理

### 数据处理 / Data Pipeline
- **预处理**：自动数据清洗和格式转换
- **特征工程**：智能特征选择和工程
- **数据分割**：支持多种分割策略
- **泄露检测**：自动识别和移除数据泄露

## 📊 输出结果 / Output Results

### 模型性能 / Model Performance
- **准确率**：模型预测准确度
- **精确率**：正例预测准确度
- **召回率**：正例识别完整度
- **F1分数**：精确率和召回率的调和平均
- **ROC-AUC**：ROC曲线下面积
- **PR-AUC**：精确率-召回率曲线下面积

### 可视化输出 / Visualization Outputs
- `summaries/roc.png` - ROC曲线图
- `summaries/confusion_matrix.png` - 混淆矩阵
- `summaries/pr_curve.png` - 精确率-召回率曲线
- `summaries/threshold_curve.png` - 阈值优化曲线
- `summaries/overdue_breakdown_gui.png` - 逾期分解图
- `summaries/correlations_gui.png` - 相关性热图

### 诊断报告 / Diagnostic Reports
- `summaries/leakage_report.txt` - 数据泄露诊断报告
- `summaries/summary_*.md` - 训练摘要报告
- `summaries/summary_*.txt` - 文本格式摘要

## 🚨 重要说明 / Important Notes

### 数据泄露防护 / Data Leakage Prevention
- 系统已修复"事后信息"导致的数据泄露问题
- 自动识别和移除包含未来信息的特征
- 使用申请时点可用的特征进行预测
- 修复后指标更符合实际业务难度

### GPU加速支持 / GPU Acceleration Support
- **XGBoost专用**：仅XGBoost模型支持GPU加速
- **性能提升**：3.2M样本数据集可获得3-5倍训练速度提升
- **自动检测**：系统自动检测GPU可用性，不可用时回退CPU
- **其他模型**：Random Forest和Logistic Regression保持CPU训练（已足够高效）
- **安装要求**：`pip install xgboost[gpu]`启用GPU支持

### 内存优化 / Memory Optimization
- 默认限制样本数量为10000，避免内存溢出
- 支持自定义样本数量设置
- 智能数据预处理减少内存占用
- 分批处理大数据集

### 模型评估 / Model Evaluation
- 提供多种评估指标和可视化
- 支持阈值优化和业务导向的模型选择
- 交叉验证确保结果稳定性
- 自动生成详细的评估报告

## 🙏 致谢 / Acknowledgements
- 感谢课程助教和同学的宝贵反馈
- 数据字段参考LC/LP/LCIS表结构
- 基于scikit-learn和XGBoost等开源库构建

