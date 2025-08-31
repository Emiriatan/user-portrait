import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取聚类后的数据
df = pd.read_csv('clustered_data.csv', encoding='utf-8')

# 计算轮廓系数评估聚类效果
features = ['年龄', '下单次数', '视力', '年收入', '年消费', 'R', 'F', 'M', '消费收入比', '活跃度']
X = df[features]
X_scaled = (X - X.mean()) / X.std()

# 计算轮廓系数
silhouette_avg = silhouette_score(X_scaled, df['聚类标签'])
print(f"聚类结果的平均轮廓系数: {silhouette_avg:.3f}")

# 分析各群体特征并命名
cluster_analysis = df.groupby('聚类标签').agg({
    '年龄': 'mean',
    '下单次数': 'mean',
    '年收入': 'mean',
    '年消费': 'mean',
    '活跃度': 'mean',
    '消费收入比': 'mean'
}).round(2)

print("\n各群体特征分析:")
print(cluster_analysis)

# 为各群体命名
print("\n群体命名与特征描述:")
for cluster_id in sorted(df['聚类标签'].unique()):
    cluster_data = df[df['聚类标签'] == cluster_id]
    avg_age = cluster_data['年龄'].mean()
    avg_income = cluster_data['年收入'].mean()
    avg_consumption = cluster_data['年消费'].mean()
    avg_frequency = cluster_data['下单次数'].mean()
    avg_activity = cluster_data['活跃度'].mean()
    product_dist = cluster_data['产品类别'].value_counts()
    
    # 根据特征为群体命名
    if avg_consumption > 150:
        cluster_name = "高消费彩妆群体"
    elif avg_age > 30 and avg_income > 60000:
        cluster_name = "中年高收入眼镜群体"
    elif avg_age < 25 and avg_activity > 0.8:
        cluster_name = "年轻活跃护眼群体"
    else:
        cluster_name = "普通眼镜护眼群体"
    
    print(f"\n群体 {cluster_id} ({cluster_name}):")
    print(f"  用户数量: {len(cluster_data)} ({len(cluster_data)/len(df)*100:.1f}%)")
    print(f"  平均年龄: {avg_age:.1f}岁")
    print(f"  平均年收入: {avg_income:.0f}元")
    print(f"  平均年消费: {avg_consumption:.0f}元")
    print(f"  平均下单次数: {avg_frequency:.1f}次")
    print(f"  平均活跃度: {avg_activity:.2f}")
    print(f"  主要产品偏好: {product_dist.index[0]} ({product_dist.iloc[0]/len(cluster_data)*100:.1f}%)")
    
    # 特别分析疲劳滴眼液用户
    eye_drop_users = cluster_data[cluster_data['产品类别'] == '护眼类']
    if len(eye_drop_users) > 0:
        print(f"  疲劳滴眼液用户: {len(eye_drop_users)} ({len(eye_drop_users)/len(cluster_data)*100:.1f}%)")
        print(f"  疲劳滴眼液用户平均消费: {eye_drop_users['年消费'].mean():.0f}元")

# 疲劳滴眼液用户专门分析
eye_drop_users = df[df['产品类别'] == '护眼类']
print(f"\n=== 疲劳滴眼液用户专门分析 ===")
print(f"总用户数: {len(eye_drop_users)}")

# 分析疲劳滴眼液用户在各群体中的分布
eye_drop_cluster_dist = eye_drop_users['聚类标签'].value_counts()
print("\n疲劳滴眼液用户在各群体中的分布:")
for cluster_id, count in eye_drop_cluster_dist.items():
    cluster_total = len(df[df['聚类标签'] == cluster_id])
    print(f"  群体 {cluster_id}: {count} 用户 ({count/len(eye_drop_users)*100:.1f}%, 占该群体 {count/cluster_total*100:.1f}%)")

# 生成结果分析报告
with open('result_analysis.txt', 'w', encoding='utf-8') as f:
    f.write("=== 用户分群结果分析报告 ===\n\n")
    
    f.write(f"聚类结果的平均轮廓系数: {silhouette_avg:.3f}\n")
    if silhouette_avg > 0.5:
        f.write("聚类效果: 良好\n")
    elif silhouette_avg > 0.3:
        f.write("聚类效果: 一般\n")
    else:
        f.write("聚类效果: 较差\n")
    
    f.write("\n各群体特征分析:\n")
    f.write(cluster_analysis.to_string())
    
    f.write("\n\n群体命名与特征描述:\n")
    for cluster_id in sorted(df['聚类标签'].unique()):
        cluster_data = df[df['聚类标签'] == cluster_id]
        avg_age = cluster_data['年龄'].mean()
        avg_income = cluster_data['年收入'].mean()
        avg_consumption = cluster_data['年消费'].mean()
        avg_frequency = cluster_data['下单次数'].mean()
        avg_activity = cluster_data['活跃度'].mean()
        product_dist = cluster_data['产品类别'].value_counts()
        
        # 根据特征为群体命名
        if avg_consumption > 150:
            cluster_name = "高消费彩妆群体"
        elif avg_age > 30 and avg_income > 60000:
            cluster_name = "中年高收入眼镜群体"
        elif avg_age < 25 and avg_activity > 0.8:
            cluster_name = "年轻活跃护眼群体"
        else:
            cluster_name = "普通眼镜护眼群体"
        
        f.write(f"\n群体 {cluster_id} ({cluster_name}):\n")
        f.write(f"  用户数量: {len(cluster_data)} ({len(cluster_data)/len(df)*100:.1f}%)\n")
        f.write(f"  平均年龄: {avg_age:.1f}岁\n")
        f.write(f"  平均年收入: {avg_income:.0f}元\n")
        f.write(f"  平均年消费: {avg_consumption:.0f}元\n")
        f.write(f"  平均下单次数: {avg_frequency:.1f}次\n")
        f.write(f"  平均活跃度: {avg_activity:.2f}\n")
        f.write(f"  主要产品偏好: {product_dist.index[0]} ({product_dist.iloc[0]/len(cluster_data)*100:.1f}%)\n")
        
        # 特别分析疲劳滴眼液用户
        eye_drop_users_cluster = cluster_data[cluster_data['产品类别'] == '护眼类']
        if len(eye_drop_users_cluster) > 0:
            f.write(f"  疲劳滴眼液用户: {len(eye_drop_users_cluster)} ({len(eye_drop_users_cluster)/len(cluster_data)*100:.1f}%)\n")
            f.write(f"  疲劳滴眼液用户平均消费: {eye_drop_users_cluster['年消费'].mean():.0f}元\n")
    
    f.write(f"\n=== 疲劳滴眼液用户专门分析 ===\n")
    f.write(f"总用户数: {len(eye_drop_users)}\n")
    
    f.write("\n疲劳滴眼液用户在各群体中的分布:\n")
    for cluster_id, count in eye_drop_cluster_dist.items():
        cluster_total = len(df[df['聚类标签'] == cluster_id])
        f.write(f"  群体 {cluster_id}: {count} 用户 ({count/len(eye_drop_users)*100:.1f}%, 占该群体 {count/cluster_total*100:.1f}%)\n")

print("\n结果分析与验证完成")
print("分析报告已保存到 result_analysis.txt")