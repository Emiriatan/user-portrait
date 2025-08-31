import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取原始数据
df = pd.read_csv('爆款产品.csv', encoding='utf-8')

# 重命名列
df.columns = ['用户编号', '年龄', '性别', '状态', '下单次数', '视力', '年收入', '年消费', '近期购买产品', '已注册月']

# 筛选出只购买疲劳滴眼液的用户
eye_drop_users = df[df['近期购买产品'].str.contains('敦乐视疲劳滴眼液')]

# 创建分析报告
print("=== 疲劳滴眼液用户专门分析报告 ===")
print(f"\n总用户数: {len(eye_drop_users)}")

# 年龄分布
print(f"\n年龄分布:")
print(f"平均年龄: {eye_drop_users['年龄'].mean():.1f}岁")
print(f"年龄中位数: {eye_drop_users['年龄'].median():.0f}岁")
print(f"年龄范围: {eye_drop_users['年龄'].min()}-{eye_drop_users['年龄'].max()}岁")

# 年龄分组统计
age_groups = pd.cut(eye_drop_users['年龄'], bins=[0, 25, 35, 45, 100], labels=['18-25岁', '26-35岁', '36-45岁', '46-48岁'])
age_dist = age_groups.value_counts()
print(f"\n年龄分组分布:")
for group, count in age_dist.items():
    print(f"  {group}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)")

# 性别分布
print(f"\n性别分布:")
gender_dist = eye_drop_users['性别'].value_counts()
for gender, count in gender_dist.items():
    print(f"  {gender}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)")

# 状态分布
print(f"\n社交状态分布:")
status_dist = eye_drop_users['状态'].value_counts()
for status, count in status_dist.items():
    print(f"  {status}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)")

# 消费特征
print(f"\n消费特征:")
print(f"平均年消费: {eye_drop_users['年消费'].mean():.0f}元")
print(f"年消费中位数: {eye_drop_users['年消费'].median():.0f}元")
print(f"年消费范围: {eye_drop_users['年消费'].min()}-{eye_drop_users['年消费'].max()}元")

# 收入特征
print(f"\n收入特征:")
print(f"平均年收入: {eye_drop_users['年收入'].mean():.0f}元")
print(f"年收入中位数: {eye_drop_users['年收入'].median():.0f}元")
print(f"年收入范围: {eye_drop_users['年收入'].min()}-{eye_drop_users['年收入'].max()}元")

# 购买频次
print(f"\n购买行为特征:")
print(f"平均下单次数: {eye_drop_users['下单次数'].mean():.1f}次")
print(f"下单次数中位数: {eye_drop_users['下单次数'].median():.0f}次")
print(f"下单次数范围: {eye_drop_users['下单次数'].min()}-{eye_drop_users['下单次数'].max()}次")

# 注册时长
print(f"\n用户生命周期:")
print(f"平均注册月数: {eye_drop_users['已注册月'].mean():.1f}个月")
print(f"注册月数中位数: {eye_drop_users['已注册月'].median():.0f}个月")
print(f"注册月数范围: {eye_drop_users['已注册月'].min()}-{eye_drop_users['已注册月'].max()}个月")

# 视力状况
print(f"\n视力状况:")
print(f"平均视力评分: {eye_drop_users['视力'].mean():.1f}")
print(f"视力评分范围: {eye_drop_users['视力'].min()}-{eye_drop_users['视力'].max()}")

# 消费收入比
eye_drop_users['消费收入比'] = eye_drop_users['年消费'] / eye_drop_users['年收入']
print(f"\n消费收入比:")
print(f"平均消费收入比: {eye_drop_users['消费收入比'].mean():.4f}")
print(f"消费收入比范围: {eye_drop_users['消费收入比'].min():.4f}-{eye_drop_users['消费收入比'].max():.4f}")

# 生成可视化图表
# 年龄分布直方图
plt.figure(figsize=(10, 6))
plt.hist(eye_drop_users['年龄'], bins=15, color='lightblue', edgecolor='black', alpha=0.7)
plt.xlabel('年龄')
plt.ylabel('用户数量')
plt.title('疲劳滴眼液用户年龄分布')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_age_distribution_new.png', dpi=300, bbox_inches='tight')
plt.close()

# 性别分布饼图
plt.figure(figsize=(8, 8))
gender_counts = eye_drop_users['性别'].value_counts()
plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
plt.title('疲劳滴眼液用户性别分布')
plt.savefig('charts/eye_drop_gender_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 年消费分布直方图
plt.figure(figsize=(10, 6))
plt.hist(eye_drop_users['年消费'], bins=15, color='lightgreen', edgecolor='black', alpha=0.7)
plt.xlabel('年消费 (元)')
plt.ylabel('用户数量')
plt.title('疲劳滴眼液用户年消费分布')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_consumption_distribution_new.png', dpi=300, bbox_inches='tight')
plt.close()

# 年龄与年消费散点图
plt.figure(figsize=(10, 6))
plt.scatter(eye_drop_users['年龄'], eye_drop_users['年消费'], alpha=0.6, color='orange')
plt.xlabel('年龄')
plt.ylabel('年消费 (元)')
plt.title('疲劳滴眼液用户年龄与年消费关系')
plt.grid(True, alpha=0.3)
plt.savefig('charts/eye_drop_age_consumption_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

# 保存分析结果到MD文件
with open('疲劳滴眼液用户分析报告.md', 'w', encoding='utf-8') as f:
    f.write("# 疲劳滴眼液用户专门分析报告\n\n")
    f.write(f"## 基本信息\n")
    f.write(f"- 总用户数: {len(eye_drop_users)}\n\n")
    
    f.write(f"## 年龄分布\n")
    f.write(f"- 平均年龄: {eye_drop_users['年龄'].mean():.1f}岁\n")
    f.write(f"- 年龄中位数: {eye_drop_users['年龄'].median():.0f}岁\n")
    f.write(f"- 年龄范围: {eye_drop_users['年龄'].min()}-{eye_drop_users['年龄'].max()}岁\n\n")
    
    f.write(f"### 年龄分组分布\n")
    for group, count in age_dist.items():
        f.write(f"- {group}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)\n")
    
    f.write(f"\n## 性别分布\n")
    for gender, count in gender_dist.items():
        f.write(f"- {gender}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)\n")
    
    f.write(f"\n## 社交状态分布\n")
    for status, count in status_dist.items():
        f.write(f"- {status}: {count}人 ({count/len(eye_drop_users)*100:.1f}%)\n")
    
    f.write(f"\n## 消费特征\n")
    f.write(f"- 平均年消费: {eye_drop_users['年消费'].mean():.0f}元\n")
    f.write(f"- 年消费中位数: {eye_drop_users['年消费'].median():.0f}元\n")
    f.write(f"- 年消费范围: {eye_drop_users['年消费'].min()}-{eye_drop_users['年消费'].max()}元\n")
    
    f.write(f"\n## 收入特征\n")
    f.write(f"- 平均年收入: {eye_drop_users['年收入'].mean():.0f}元\n")
    f.write(f"- 年收入中位数: {eye_drop_users['年收入'].median():.0f}元\n")
    f.write(f"- 年收入范围: {eye_drop_users['年收入'].min()}-{eye_drop_users['年收入'].max()}元\n")
    
    f.write(f"\n## 购买行为特征\n")
    f.write(f"- 平均下单次数: {eye_drop_users['下单次数'].mean():.1f}次\n")
    f.write(f"- 下单次数中位数: {eye_drop_users['下单次数'].median():.0f}次\n")
    f.write(f"- 下单次数范围: {eye_drop_users['下单次数'].min()}-{eye_drop_users['下单次数'].max()}次\n")
    
    f.write(f"\n## 用户生命周期\n")
    f.write(f"- 平均注册月数: {eye_drop_users['已注册月'].mean():.1f}个月\n")
    f.write(f"- 注册月数中位数: {eye_drop_users['已注册月'].median():.0f}个月\n")
    f.write(f"- 注册月数范围: {eye_drop_users['已注册月'].min()}-{eye_drop_users['已注册月'].max()}个月\n")
    
    f.write(f"\n## 视力状况\n")
    f.write(f"- 平均视力评分: {eye_drop_users['视力'].mean():.1f}\n")
    f.write(f"- 视力评分范围: {eye_drop_users['视力'].min()}-{eye_drop_users['视力'].max()}\n")
    
    f.write(f"\n## 消费收入比\n")
    f.write(f"- 平均消费收入比: {eye_drop_users['消费收入比'].mean():.4f}\n")
    f.write(f"- 消费收入比范围: {eye_drop_users['消费收入比'].min():.4f}-{eye_drop_users['消费收入比'].max():.4f}\n")

print("\n疲劳滴眼液用户专门分析完成")
print("分析报告已保存到 疲劳滴眼液用户分析报告.md")
print("可视化图表已保存到 charts 目录中")