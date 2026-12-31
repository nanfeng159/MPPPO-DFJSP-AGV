from pylab import mpl
mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False

import pandas as pd
import matplotlib.pyplot as plt

# 整理 C_max 数据
cmax_data = {
    '数据集': ['sdata', 'edata', 'rdata', 'vdata'],
    'CP': [2975.1, 2920.5, 2398.9, 2538.5],
    'TS': [2984.2, 2873.6, 2415.6, 1787.0],
    'HJS': [2984.6, 2955.2, 2764.2, 2640.6],
    'HGNN': [3379.3, 3271.1, 2974.8, 2687.2],
    '本文方法': [2811.7, 2746.2, 2640.0, 2604.1]
}
df_cmax = pd.DataFrame(cmax_data)

# 整理时间数据
time_data = {
    '数据集': ['sdata', 'edata', 'rdata', 'vdata'],
    'CP': ['-', 1592, 1661, 1673],
    'TS': [1542, 1592, 1661, 1673],
    'HJS': [41.4, 41.0, 40.9, 41.3],
    'HGNN': [72.5, 79.4, 77.0, 72.2],
    '本文方法': [71.7, 69.8, 70.5, 71.2]
}
df_time = pd.DataFrame(time_data)

colors = ['#f5e40b', '#f77d57', '#823b0b', '#9966ff', '#a8d08d', '#61bbf9']
methods = ['CP', 'TS', 'HJS', 'HGNN', '本文方法']

# 绘制 C_max 对比图
plt.figure(figsize=(9, 6))
x_cmax = df_cmax['数据集']
for i, method in enumerate(methods):
    y_cmax = df_cmax[method]
    plt.plot(x_cmax, y_cmax, color=colors[i], linewidth=2, label=method, marker='o')
    # 仅标注本文方法
    if method == '本文方法':
        for idx, (xi, yi) in enumerate(zip(x_cmax, y_cmax)):
            plt.text(xi, yi, f'{yi:.1f}', ha='center', va='bottom', fontsize=10, rotation=30)

plt.xlabel('数据集', fontsize=12)
plt.ylabel('完工时间', fontsize=12)
plt.title('不同方法在各数据集上的完工时间对比(单位:s)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.tight_layout()
# plt.savefig(r'C:\Users\qhk\Desktop\大论文\图\PPT/cmax_comparison.svg', bbox_inches='tight')
plt.show()

# 绘制时间对比图
plt.figure(figsize=(9, 6))
x_time = df_time['数据集']
for i, method in enumerate(methods):
    y_time = pd.to_numeric(df_time[method], errors='coerce')  # 处理无效值
    plt.plot(x_time, y_time, color=colors[i], linewidth=2, label=method, marker='o')
    # 仅标注本文方法
    if method == '本文方法':
        for idx, (xi, yi) in enumerate(zip(x_time, y_time)):
            # 处理可能的 NaN 值
            if pd.notna(yi):
                plt.text(xi, yi, f'{yi:.1f}', ha='center', va='bottom', fontsize=10, rotation=30)

plt.xlabel('数据集', fontsize=12)
plt.ylabel('时间', fontsize=12)
plt.title('不同方法在各数据集上的时间对比(单位:s)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.tight_layout()
# plt.savefig(r'C:\Users\qhk\Desktop\大论文\图\PPT/time_comparison.svg', bbox_inches='tight')
plt.show()