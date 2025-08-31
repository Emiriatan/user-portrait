import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_csv('爆款产品.csv', encoding='utf-8')

# 数据清洗和预处理
# 重命名列
df.columns = ['用户编号', '年龄', '性别', '状态', '下单次数', '视力', '年收入', '年消费', '近期购买产品', '已注册月']

# 处理产品名称，提取产品类别
def categorize_product(product):
    if '贝尔防蓝光眼镜' in product:
        return '眼镜类'
    elif '敦乐视疲劳滴眼液' in product:
        return '护眼类'
    elif '9色钻石珠光眼影盘' in product:
        return '彩妆类'
    else:
        return '其他'

df['产品类别'] = df['近期购买产品'].apply(categorize_product)

# 创建用户价值指标
df['消费收入比'] = df['年消费'] / df['年收入']

# 创建活跃度指标
df['活跃度'] = df['下单次数'] / df['已注册月']

# 年龄分组
df['年龄分组'] = pd.cut(df['年龄'], bins=[0, 25, 40, 100], labels=['青年', '中年', '老年'])

# 收入分组
df['收入分组'] = pd.cut(df['年收入'], bins=[0, 30000, 60000, 200000], labels=['低收入', '中等收入', '高收入'])

# 消费分组
df['消费分组'] = pd.cut(df['年消费'], bins=[0, 100, 200, 1000], labels=['低消费', '中消费', '高消费'])

# 保存处理后的数据
df.to_csv('processed_data.csv', index=False, encoding='utf-8')

print("数据清洗与预处理完成")
print(f"数据集大小: {df.shape}")
print("\n前5行数据:")
print(df.head())
print("\n数据基本信息:")
print(df.info())
print("\n数值型变量描述性统计:")
print(df.describe())