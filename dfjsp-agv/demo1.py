from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号

import pandas as pd
import matplotlib.pyplot as plt

# 构造表格数据
data = {
    '数据集': ['MKT01', 'MKT02', 'MKT03', 'MKT04', 'MKT05', 'MKT06', 'MKT07', 'MKT08', 'MKT09', 'MKT10'],
    'LAHC': [187, 148, 371, 225, 312, 389.5, 291, 846, 794, 712.5],
    'TS': [187, 134, 342, 254, 310, 336.5, 289, 770.5, 709, 616.5],
    'HJS': [196, 183, 414, 248, 432, 422, 315, 934, 740, 697],
    'HGNN': [206, 196, 492, 287, 472, 425, 356, 1025, 873, 755],
    '本文方法': [187, 138, 387, 230, 336, 349, 301, 928, 761, 668]
}
df = pd.DataFrame(data)

# 运行时间数据
time_data = {
    '数据集': ['MKT01', 'MKT02', 'MKT03', 'MKT04', 'MKT05', 'MKT06', 'MKT07', 'MKT08', 'MKT09', 'MKT10'],
    'LAHC': [209.8, 241.5, 2678.9, 371.8, 483.7, 3544.0, 582.7, 6809.2, 8969.9, 10768.3],
    'TS': [100, 115, 908, 465, 237, 1044, 377, 2568, 2699, 7888],
    'HJS': [1.08, 1.28, 2.70, 1.65, 1.75, 2.61, 4.15, 4.33, 5.04, 4.04],
    'HGNN': [0.84, 1.31, 1.52, 2.09, 0.99, 1.53, 0.97, 2.84, 3.01, 3.33],
    '本文方法': [0.78, 1.28, 1.50, 2.12, 0.92, 1.68, 0.79, 2.81, 3.30, 3.05]
}
df_time = pd.DataFrame(time_data)

# 颜色与方法
colors = ['#f5e40b', '#823b0b', '#9966ff', '#a8d08d', '#61bbf9']
methods = ['LAHC', 'TS', 'HJS', 'HGNN', '本文方法']
maker = ['o', 'v', 's', 'x', 'p']

# 绘制完工时间对比图
plt.figure(figsize=(10, 6))
x = df['数据集']
for i, method in enumerate(methods):
    y = df[method]
    plt.plot(x, y, color=colors[i], linewidth=1.8, label=method, marker=maker[i], markersize=6)

    # prev_val = None
    # for idx, (xi, yi) in enumerate(zip(x, y)):
    #     if yi != prev_val:  # 仅标注数值变化的点
    #         # 根据数值变化方向调整文本位置
    #         va = 'bottom' if (prev_val is None or yi > prev_val) else 'top'
    #         plt.text(xi, yi, f'{yi}', ha='center', va=va, fontsize=10, rotation=30)
    #         prev_val = yi

plt.xlabel('算例', fontsize=12)
plt.ylabel('完工时间', fontsize=12)
plt.title('不同方法在数据集3上的完工时间对比(单位:s)', fontsize=14)
plt.legend(fontsize=12, loc='lower right')
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig(r'C:\Users\qhk\Desktop\大论文\图\PPT/data3.svg', bbox_inches='tight')
plt.show()

# 绘制运行时间对比图
plt.figure(figsize=(10, 6))
for i, method in enumerate(methods):
    y = df_time[method]
    plt.plot(df_time['数据集'], y, color=colors[i], linewidth=1.8,
             label=method, marker=maker[i], markersize=6)

plt.xlabel('算例', fontsize=12)
plt.ylabel('运行时间', fontsize=12)
plt.title('不同方法在数据集3上的运行时间对比(单位:s)', fontsize=14)
plt.legend(fontsize=12, loc='upper left')
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig(r'C:\Users\qhk\Desktop\大论文\图\PPT/datatime.svg', bbox_inches='tight')
plt.show()