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

# 创建图表目录
import os
if not os.path.exists('charts'):
    os.makedirs('charts')

# 1. 用户年龄分布直方图
plt.figure(figsize=(10, 6))
plt.hist(df['年龄'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.xlabel('年龄')
plt.ylabel('用户数量')
plt.title('用户年龄分布')
plt.grid(True, alpha=0.3)
plt.savefig('charts/age_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. 各产品类别用户数量饼图
plt.figure(figsize=(8, 8))
product_counts = df['产品类别'].value_counts()
plt.pie(product_counts.values, labels=product_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('各产品类别用户分布')
plt.savefig('charts/product_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. 年收入与年消费散点图
plt.figure(figsize=(10, 6))
plt.scatter(df['年收入'], df['年消费'], alpha=0.6, color='green')
plt.xlabel('年收入')
plt.ylabel('年消费')
plt.title('年收入与年消费关系')
plt.grid(True, alpha=0.3)
plt.savefig('charts/income_consumption_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. 疲劳滴眼液用户特征分析图
eye_drop_users = df[df['产品类别'] == '护眼类']

# 疲劳滴眼液用户年龄分布
plt.figure(figsize=(10, 6))
plt.hist(eye_drop_users['年龄'], bins=15, color='lightblue', edgecolor='black', alpha=0.7)
plt.xlabel('年龄')
plt.ylabel('用户数量')
plt.title('疲劳滴眼液用户年龄分布')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_age_distribution_new.png', dpi=300, bbox_inches='tight')
plt.close()

# 疲劳滴眼液用户年消费分布
plt.figure(figsize=(10, 6))
plt.hist(eye_drop_users['年消费'], bins=15, color='lightgreen', edgecolor='black', alpha=0.7)
plt.xlabel('年消费')
plt.ylabel('用户数量')
plt.title('疲劳滴眼液用户年消费分布')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_consumption_distribution_new.png', dpi=300, bbox_inches='tight')
plt.close()

# 疲劳滴眼液用户年龄与年消费散点图
plt.figure(figsize=(10, 6))
plt.scatter(eye_drop_users['年龄'], eye_drop_users['年消费'], alpha=0.6, color='orange')
plt.xlabel('年龄')
plt.ylabel('年消费')
plt.title('疲劳滴眼液用户年龄与年消费关系')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_age_consumption_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. 疲劳滴眼液用户性别分布饼图
plt.figure(figsize=(8, 8))
gender_counts = eye_drop_users['性别'].value_counts()
plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
plt.title('疲劳滴眼液用户性别分布')
plt.savefig('charts/eye_drop_gender_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. 性别与产品偏好的关系
plt.figure(figsize=(10, 6))
gender_product = pd.crosstab(df['性别'], df['产品类别'])
gender_product.plot(kind='bar', color=['skyblue', 'lightcoral', 'lightgreen'])
plt.xlabel('性别')
plt.ylabel('用户数量')
plt.title('性别与产品偏好的关系')
plt.legend(title='产品类别')
plt.xticks(rotation=0)
plt.savefig('charts/gender_product_preference.png', dpi=300, bbox_inches='tight')
plt.close()

print("可视化图表生成完成")
print("图表已保存到 charts 目录中:")
print("- age_distribution.png: 用户年龄分布直方图")
print("- product_distribution.png: 各产品类别用户数量饼图")
print("- income_consumption_scatter.png: 年收入与年消费散点图")
print("- eye_drop_age_distribution_new.png: 疲劳滴眼液用户年龄分布")
print("- eye_drop_consumption_distribution_new.png: 疲劳滴眼液用户年消费分布")
print("- eye_drop_age_consumption_scatter.png: 疲劳滴眼液用户年龄与年消费关系")
print("- eye_drop_gender_distribution.png: 疲劳滴眼液用户性别分布")
print("- gender_product_preference.png: 性别与产品偏好的关系")