import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取处理后的数据
df = pd.read_csv('processed_data.csv', encoding='utf-8')

# 创建分析报告
print("=== 用户分群分析报告 ===")
print("\n1. 数据概览")
print(f"总用户数: {len(df)}")
print(f"字段数量: {len(df.columns)}")

# 产品类别分布
print("\n2. 产品类别分布")
product_dist = df['产品类别'].value_counts()
print(product_dist)

# 年龄分布
print("\n3. 年龄分布")
age_stats = df['年龄'].describe()
print(age_stats)

# 性别分布
print("\n4. 性别分布")
gender_dist = df['性别'].value_counts()
print(gender_dist)

# 消费水平分析
print("\n5. 消费水平分析")
consumption_stats = df['年消费'].describe()
print(consumption_stats)

# 各产品类别的消费特征
print("\n6. 各产品类别的消费特征")
product_consumption = df.groupby('产品类别')['年消费'].agg(['count', 'mean', 'std', 'min', 'max'])
print(product_consumption)

# 疲劳滴眼液用户的专门分析
eye_drop_users = df[df['产品类别'] == '护眼类']
print("\n7. 疲劳滴眼液用户专门分析")
print(f"用户数量: {len(eye_drop_users)}")
print(f"平均年龄: {eye_drop_users['年龄'].mean():.1f}")
print(f"平均年消费: {eye_drop_users['年消费'].mean():.1f}")
print(f"平均年收入: {eye_drop_users['年收入'].mean():.0f}")
print(f"男女比例: {len(eye_drop_users[eye_drop_users['性别']=='女'])}:{len(eye_drop_users[eye_drop_users['性别']=='男'])}")

# 活跃度分析
print("\n8. 用户活跃度分析")
activity_stats = df['活跃度'].describe()
print(activity_stats)

# 消费收入比分析
print("\n9. 消费收入比分析")
cri_stats = df['消费收入比'].describe()
print(cri_stats)

# 各产品类别的消费收入比
print("\n10. 各产品类别的消费收入比")
cri_by_product = df.groupby('产品类别')['消费收入比'].agg(['count', 'mean', 'std'])
print(cri_by_product)

# 保存统计分析结果
with open('statistical_analysis.txt', 'w', encoding='utf-8') as f:
    f.write("=== 用户分群分析报告 ===\n")
    f.write("\n1. 数据概览\n")
    f.write(f"总用户数: {len(df)}\n")
    f.write(f"字段数量: {len(df.columns)}\n")
    
    f.write("\n2. 产品类别分布\n")
    for product, count in product_dist.items():
        f.write(f"{product}: {count}\n")
    
    f.write("\n3. 年龄分布\n")
    f.write(age_stats.to_string())
    
    f.write("\n4. 性别分布\n")
    for gender, count in gender_dist.items():
        f.write(f"{gender}: {count}\n")
    
    f.write("\n5. 消费水平分析\n")
    f.write(consumption_stats.to_string())
    
    f.write("\n6. 各产品类别的消费特征\n")
    f.write(product_consumption.to_string())
    
    f.write("\n7. 疲劳滴眼液用户专门分析\n")
    f.write(f"用户数量: {len(eye_drop_users)}\n")
    f.write(f"平均年龄: {eye_drop_users['年龄'].mean():.1f}\n")
    f.write(f"平均年消费: {eye_drop_users['年消费'].mean():.1f}\n")
    f.write(f"平均年收入: {eye_drop_users['年收入'].mean():.0f}\n")
    f.write(f"男女比例: {len(eye_drop_users[eye_drop_users['性别']=='女'])}:{len(eye_drop_users[eye_drop_users['性别']=='男'])}\n")
    
    f.write("\n8. 用户活跃度分析\n")
    f.write(activity_stats.to_string())
    
    f.write("\n9. 消费收入比分析\n")
    f.write(cri_stats.to_string())
    
    f.write("\n10. 各产品类别的消费收入比\n")
    f.write(cri_by_product.to_string())

print("\n统计分析完成，结果已保存到 statistical_analysis.txt")