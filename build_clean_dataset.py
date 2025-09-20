#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建唯一干净数据集 - 从原始数据重新构建
只保留申请时点可得的特征，避免数据泄露
"""

import pandas as pd
import numpy as np
import os

def build_clean_dataset():
    """
    从原始数据构建唯一干净的训练集
    只保留申请时点可得的特征，避免数据泄露
    """
    print("🔧 开始构建唯一干净数据集...")
    
    # 1. 读取原始数据
    print("📊 读取原始数据...")
    lc = pd.read_csv('../P2P_PPDAI_DATA/LC.csv', encoding='utf-8')
    lcis = pd.read_csv('../P2P_PPDAI_DATA/LCIS.csv', encoding='utf-8')
    lp = pd.read_csv('../P2P_PPDAI_DATA/LP.csv', encoding='utf-8')
    
    print(f"LC shape: {lc.shape}")
    print(f"LCIS shape: {lcis.shape}")
    print(f"LP shape: {lp.shape}")
    
    # 2. 定义申请时点可得的特征（基于数据字典分析）
    print("\n📋 定义申请时点可得特征...")
    
    # LC表中的申请时点特征
    lc_safe_features = [
        'ListingId',           # 标的ID
        '借款金额',            # 借款金额
        '借款期限',            # 借款期限
        '借款利率',            # 借款利率
        '借款成功日期',        # 借款成功日期
        '初始评级',            # 初始评级
        '借款类型',            # 借款类型
        '是否首标',            # 是否首标
        '年龄',               # 年龄
        '性别',               # 性别
        '手机认证',            # 手机认证
        '户口认证',            # 户口认证
        '视频认证',            # 视频认证
        '学历认证',            # 学历认证
        '征信认证',            # 征信认证
        '淘宝认证',            # 淘宝认证
        '历史成功借款次数',     # 历史成功借款次数
        '历史成功借款金额',     # 历史成功借款金额
        '总待还本金',          # 总待还本金（历史）
        '历史正常还款期数',     # 历史正常还款期数
        '历史逾期还款期数'      # 历史逾期还款期数
    ]
    
    # LCIS表中的申请时点特征（只保留投资者侧信息）
    lcis_safe_features = [
        'ListingId',           # 标的ID
        '我的投资金额'         # 我的投资金额（投资者侧，申请时可得）
    ]
    
    print(f"✅ LC安全特征: {len(lc_safe_features)} 个")
    print(f"✅ LCIS安全特征: {len(lcis_safe_features)} 个")
    
    # 3. 从LC表提取安全特征
    print("\n🧹 提取LC安全特征...")
    lc_clean = lc[lc_safe_features].copy()
    
    # 4. 从LCIS表提取安全特征并聚合
    print("🧹 提取LCIS安全特征...")
    lcis_clean = lcis[lcis_safe_features].copy()
    
    # 按ListingId聚合LCIS数据
    lcis_agg = lcis_clean.groupby('ListingId').agg({
        '我的投资金额': ['sum', 'count', 'mean']  # 总投资金额、投资人数、平均投资金额
    }).reset_index()
    
    # 重命名列
    lcis_agg.columns = ['ListingId', 'total_investment', 'num_investors', 'avg_investment']
    
    print(f"LCIS聚合后: {lcis_agg.shape}")
    
    # 5. 从LP表生成标的级标签
    print("\n🏷️ 生成标的级标签...")
    
    # 从LP表生成每个标的的逾期状态
    # 逾期定义：还款状态为2（已逾期还款）或4（已部分还款）
    lp_label = lp.groupby('ListingId').agg({
        '还款状态': lambda x: 1 if any(status in [2, 4] for status in x) else 0  # 1=逾期，0=正常
    }).reset_index()
    
    lp_label.columns = ['ListingId', 'is_default']
    
    print(f"LP标签生成: {lp_label.shape}")
    print(f"逾期分布: {lp_label['is_default'].value_counts()}")
    
    # 6. 合并所有数据
    print("\n🔗 合并数据...")
    
    # 先合并LC和LCIS
    df = pd.merge(lc_clean, lcis_agg, on='ListingId', how='left')
    
    # 再合并标签
    df = pd.merge(df, lp_label, on='ListingId', how='inner')
    
    print(f"合并后数据: {df.shape}")
    
    # 7. 数据清洗
    print("\n🧹 数据清洗...")
    
    # 处理日期列
    if '借款成功日期' in df.columns:
        df['借款成功日期'] = pd.to_datetime(df['借款成功日期'], errors='coerce')
    
    # 处理分类变量（简单编码）
    categorical_cols = ['初始评级', '借款类型', '是否首标', '性别', 
                       '手机认证', '户口认证', '视频认证', '学历认证', '征信认证', '淘宝认证']
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.Categorical(df[col]).codes
    
    # 处理缺失值
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # 移除缺失值行
    df = df.dropna()
    
    print(f"清洗后数据: {df.shape}")
    
    # 8. 保存唯一干净数据集
    output_file = 'train.csv'
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    print(f"\n✅ 唯一干净数据集已保存: {output_file}")
    print(f"📊 最终数据: {df.shape}")
    print(f"📋 特征列表: {list(df.columns)}")
    
    # 显示目标变量分布
    target_dist = df['is_default'].value_counts()
    print(f"\n📊 目标变量分布:")
    print(target_dist)
    print(f"逾期率: {target_dist[1] / len(df):.4f}")
    
    # 显示特征统计
    print(f"\n📈 特征统计:")
    print(df.describe())
    
    return output_file

if __name__ == "__main__":
    build_clean_dataset()
