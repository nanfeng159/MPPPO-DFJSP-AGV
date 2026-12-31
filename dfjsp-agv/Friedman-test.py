import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare
import matplotlib.pyplot as plt
import seaborn as sns

# methods = ['LAHC', 'CP', 'TS', 'DQNMA', 'HJS', 'Ours', 'HGNNR', 'HGNN' ]
# methods = ['LAHC', 'CP', 'TS', 'DQNMA', 'HJS', 'HGNNR', 'HGNN', 'Ours']
# methods = ['LAHC', 'TS', 'DQNMA', 'HJS', 'HGNNR', 'HGNN', 'Ours']   # dataset2
methods = ['TS', 'DQNMA', 'HJS', 'HGNNR', 'HGNN', 'Ours']  # dataset2-time

# Cmax数据
# data = np.array([
#     [138, 136, 136, 158, 168, 188, 212, 146],
#     [114, 114, 114, 122, 124, 150, 132, 114],
#     [120, 120, 120, 128, 182, 182, 200, 120],
#     [144, 144, 144, 190, 188, 186, 198, 144],
#     [138, 138, 138, 154, 156, 164, 184, 138],
#     [110, 108, 110, 118, 128, 132, 144, 108],
#     [291, 263, 261, 296, 278, 280, 292, 261],
#     [178, 178, 178, 173, 204, 202, 222, 173],
#     [144, 144, 144, 147, 166, 162, 186, 144],
#     [174, 174, 174, 206, 198, 220, 216, 174],
# ])

# data = np.array([
#     [554.3, 81.0, 24, 52.4, 0.5, 0.2, 0.2, 0.2],
#     [21.1, 76.4, 16, 57.6, 0.4, 0.2, 0.2, 0.2],
#     [4.4, 84.1, 16, 49.5, 0.4, 0.2, 0.2, 0.2],
#     [280.6, 4.0, 19, 48.5, 0.3, 0.2, 0.2, 0.2],
#     [2.3, 1.4, 14, 47.2, 0.2, 0.2, 0.2, 0.2],
#     [42.1, 21.4, 19, 44.4, 0.2, 0.2, 0.2, 0.2],
#     [9852.2, 29.1, 23, 44.2, 0.2, 0.2, 0.2, 0.2],
#     [131.7, 12.2, 21, 50.3, 0.3, 0.2, 0.2, 0.2],
#     [43.1, 19.0, 17, 52.1, 0.2, 0.2, 0.2, 0.2],
#     [1396.5, 96.1, 35, 54.1, 0.1, 0.2, 0.2, 0.2],
# ])
# data = np.array([
#     [2975.1, 2984.2, 2872.8, 2984.6, 3253.2, 3379.3, 2811.7],
#     [2920.5, 2873.6, 2753.6, 2955.2, 3247.4, 3271.1, 2746.2],
#     [2398.9, 2415.6, 2693.2, 2764.2, 3084.8, 2974.8, 2640.0],
#     [2538.5, 1787.0, 2378.3, 2640.6, 2640.9, 2604.2, 2387.1],
# ])
data = np.array([
    [1542, 103.4, 1.0, 1.2, 1.8, 1.8],
    [1592, 106.6, 1.0, 1.3, 2.6, 1.7],
    [1661, 102.1, 1.0, 1.2, 1.9, 1.8],
    [1673, 101.0, 1.0, 1.2, 1.8, 1.7],
])
# Friedman检验
stat, p = friedmanchisquare(*data.T)
print(f"Friedman test statistic: {stat:.4f}, p-value: {p:.4f}")

# 平均排名
ranks = np.argsort(np.argsort(data, axis=1), axis=1) + 1
avg_ranks = np.mean(ranks, axis=0)

# Nemenyi事后检验
nemenyi_results = sp.posthoc_nemenyi_friedman(data)
nemenyi_results.index = methods
nemenyi_results.columns = methods

# 统计最小/平均p值 + 显著差异数量
min_p_values = []
mean_p_values = []
significant_counts = []

for method in methods:
    others = nemenyi_results.loc[method].drop(method)
    min_p_values.append(others.min())
    mean_p_values.append(others.mean())
    significant_counts.append((others < 0.05).sum())

# 汇总为表格
summary_df = pd.DataFrame({
    'Method': methods,
    'Average Rank': avg_ranks,
    'Min p-value': min_p_values,
    'Mean p-value': mean_p_values,
    'Significant Count (p < 0.05)': significant_counts
}).sort_values(by='Average Rank')

# 输出表格
print("\nDetailed Comparison Table:")
print(summary_df.to_string(index=False))

print("\nNemenyi post-hoc p-values (lower than 0.05 indicates significant difference):")
print(nemenyi_results.round(3))

# 可视化 p 值矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(nemenyi_results, annot=True, fmt=".3f", cmap="coolwarm", cbar=True)
# plt.title("Nemenyi Post-hoc Test p-value Matrix")
plt.tight_layout()
# plt.savefig(r'C:\Users\qhk\Desktop\小论文修改/dataset2-time.pdf', bbox_inches='tight')
plt.show()
