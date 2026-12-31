# import matplotlib.pyplot as plt
# import numpy as np
# from pylab import mpl
#
# # 设置中文字体
# mpl.rcParams["font.sans-serif"] = ["SimHei"]
# mpl.rcParams["axes.unicode_minus"] = False
#
# # 创建数据
# x = np.array([1, 2, 3, 4, 5])
# y = np.array([1, 2, 3])
# z1 = np.array([[0.8, 0, 0, 0.2, 0],
#                [0.27, 0.40, 0.27, 0.07, 0],
#                [0.53, 0, 0.27, 0.13, 0.07]])  # 三个数据轴
#
# # 创建自定义标签
# x_labels = ['MPPPO', 'Luo_DQN', 'Chang_DDQN', 'Lu_DDQN', 'TS_DDQN']
# y_labels = ['5-3', '10-5', '20-10']
#
# # 绘制图形
# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
#
# # 指定每个x标签对应的颜色
# colores = ['#2878b5', '#9ac9db', '#f8ac8c', '#c82423', '#ff8884']
#
# # 绘制三维柱状图
# for i, yi in enumerate(y):
#     ax.bar3d(x - 0.25, np.ones_like(x) * yi - 0.125, np.zeros_like(x), 0.5, 0.25, z1[i], zsort='average', color=colores)
#
# # 设置坐标轴标签
# ax.set_xlabel('算法')
# ax.set_ylabel('机器-AGV数量')
# ax.set_zlabel('优胜率')
#
# # 设置自定义标签
# ax.set_xticks(x)
# ax.set_xticklabels(x_labels)
# ax.set_yticks(y)
# ax.set_yticklabels(y_labels)
# # 设置标题
# ax.set_title('λ_mew = 50')
#
#
# # 显示图形
# plt.show()

import matplotlib.pyplot as plt
import numpy as np
from pylab import mpl

# 设置中文字体
mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False

# 创建数据
x = np.array([1, 2, 3, 4])  # 算法数量
y = np.array([1, 2, 3])     # 机器-AGV数量
z_data = [   #  ['MAPPO', 'yuan_DDQN', 'Chang_DDQN', 'Luo_DQN']
    np.array([[0.6, 0.07, 0.33, 0],
              [0.6, 0.27, 0, 0.13],
              [0.33, 0.33, 0.33, 0]]),
    np.array([[0.8, 0.07, 0, 0.13],
              [0.8, 0.07, 0, 0.13],
              [0.27, 0.6, 0.07, 0.07]]),
    np.array([[0.6, 0.33, 0, 0.07],
              [0.53, 0.33, 0, 0.13],
              [0.33, 0.33, 0.27, 0.07]])
]

# 创建自定义标签
x_labels = ['MPPPO', 'Yuan_DDQN', 'Chang_DDQN', 'Luo_DQN']
y_labels = ['5-3', '10-5', '20-10']

# 创建画布和子图
fig, axs = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': '3d'})

# 指定每个x标签对应的颜色
colors = ['#2878b5', '#9ac9db', '#f8ac8c', '#c82423']
title = ['λ_new = 50', 'λ_new = 100', 'λ_new = 200']

for i, ax in enumerate(axs):
    for j, yi in enumerate(y):
        ax.bar3d(x - 0.25, np.ones_like(x) * yi - 0.125, np.zeros_like(x),
                 0.5, 0.25, z_data[i][j], zsort='average', color=colors)

    # 设置坐标轴标签
    ax.set_xlabel('算法')
    # ax.set_xlabel('Algorithm')

    ax.set_ylabel('机器-AGV数量')
    # ax.set_ylabel('Machine-AGV')

    # 添加旋转的文本
    ax.text2D(1.06, 0.5, '优胜率', transform=ax.transAxes, rotation=90, ha='center', va='center')
    # ax.text2D(1.06, 0.5, 'Winning Rate', transform=ax.transAxes, rotation=90, ha='center', va='center')

    # 设置自定义标签
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)

    # 设置标题
    ax.set_title(title[i])

# 保存图形
plt.savefig('figure/3D.svg', bbox_inches='tight')
# plt.savefig('figure/3D.pdf', bbox_inches='tight')

# 显示图形
plt.show()
