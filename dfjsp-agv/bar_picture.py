import matplotlib.pyplot as plt
import numpy as np

# 设置字体和负号显示
plt.rcParams['font.sans-serif'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.grid'] = False

# 创建图形和坐标轴
fig, ax = plt.subplots(figsize=(10, 6))

# 定义颜色
colors = plt.cm.Set2.colors

# 数据
x_labels = ["MPPPO", "Rule1", "Rule2", "Rule3", "Rule4", "Rule5", "Rule6", "Rule7", "Rule8"]
x = np.arange(len(x_labels))  # the label locations

# Example Y-values for each of the 9 x_labels, 3 values per label
y_values_1 = [0.74, 0.19, 0, 0, 0, 0.07, 0, 0, 0]
y_values_2 = [0.70, 0.22, 0, 0, 0, 0.07, 0, 0, 0]
y_values_3 = [0.63, 0.33, 0.03, 0.03, 0.03, 0.03, 0, 0, 0]

# 条形图宽度
bar_width = 0.2

# 条形图位置
r1 = x - bar_width
r2 = x
r3 = x + bar_width

# 绘制条形图
ax.bar(r1, y_values_1, width=bar_width, label='DDT=0.5', color=colors[0])
ax.bar(r2, y_values_2, width=bar_width, label='DDT=1.0', color=colors[1])
ax.bar(r3, y_values_3, width=bar_width, label='DDT=1.5', color=colors[2])

# 添加标签和标题
ax.set_xlabel('方法')
ax.set_ylabel('优胜率')
ax.set_xticks(x)
ax.set_xticklabels(x_labels)

# 添加网格线
ax.grid(True, linestyle='--', linewidth=0.7)

# 显示刻度线
ax.tick_params(axis='both', which='both', direction='out', length=6, width=1)

# 添加图例
ax.legend()

# 调整布局
plt.tight_layout()

# 保存图形
plt.savefig('figure/bar_picture.svg', bbox_inches='tight', dpi=600)

# 显示图形
plt.show()