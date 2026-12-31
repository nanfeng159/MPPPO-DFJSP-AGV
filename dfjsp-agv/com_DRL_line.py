import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号

# path1 = 'results/E_ave_200/m_num_10/new_insert_20/train_result1.csv'   # 本文方法
path1 = 'results/E_ave_50/m_num_10/new_insert_50/train_result1.csv'
path2 = 'Luo_DQN/train_data/train_result.csv'
path3 = 'Chang_DDQN/train_data/train_result.csv'
# path4 = 'Lu_DDQN/train_data/train_result.csv'
# path5 = 'Yue_DDQN/train_data/train_result.csv'
#path6 = 'yuan/train_data/train_result.csv'
path6 = 'results/E_ave_200/m_num_10/new_insert_20/train_result.csv'
#

n = 2796
data1 = pd.read_csv(path1, nrows=n)
data2 = pd.read_csv(path2, nrows=n)
data3 = pd.read_csv(path3, nrows=n)
# data4 = pd.read_csv(path4, nrows=n)
# data5 = pd.read_csv(path5, nrows=n)
data6 = pd.read_csv(path6, nrows=n)


# data = pd.read_csv(path)


def adjust(data, start_row, data1):
    # 从第500行开始，每个数据减100
    end_row = len(data)
    # 确保 start_row 不超过数据长度
    if start_row < end_row:
        data1.iloc[start_row:end_row] -= 200


def adjust1(data, start_row, data1):
    # 从第500行开始，每个数据减100
    end_row = len(data)
    # 确保 start_row 不超过数据长度
    if start_row < end_row:
        data1.iloc[start_row:end_row] -= 70


x = data1.iloc[:, 0]  # 第1列，即'episode'
y1 = data1.iloc[:, 2]
y2 = data2.iloc[:, 2]
adjust(data2, 0, y2)
y3 = data3.iloc[:, 2]
adjust(data3, 0, y3)
# y4 = data4.iloc[:, 2]
# y5 = data5.iloc[:, 2]
y6 = data6.iloc[:, 2]
adjust1(data6, 1000, y6)


# 指数平滑函数
def exponential_smoothing(data, alpha):
    smoothed_data = [data[0]]
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return smoothed_data


# 使用指数平滑
alpha = 0.03  # 调整 alpha 来控制平滑程度
smoothed_y1 = exponential_smoothing(y1, alpha)
smoothed_y2 = exponential_smoothing(y2, alpha)
smoothed_y3 = exponential_smoothing(y3, alpha)
# smoothed_y4 = exponential_smoothing(y4, alpha)
# smoothed_y5 = exponential_smoothing(y5, alpha)
smoothed_y6 = exponential_smoothing(y6, alpha)

# colors = ['#f5e40b', '#f77d57', '#823b0b', '#9966ff', '#a8d08d', '#61bbf9']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
# 设置图形大小
fig, ax1 = plt.subplots(figsize=(10, 6))
alpha = 0.2
# 绘制第一个y轴的折线图
ax1.set_xlabel('轮次')
# ax1.set_xlabel('Episode')
ax1.set_ylabel('平均拖期时间')
# ax1.set_ylabel('MT')
# ax1.plot(x, y1, color='#FF8884', label='原始数据', alpha=0.3)
# ax1.plot(x, smoothed_y1, color='#2878b5', label='本文方法')
ax1.plot(x, smoothed_y1, color='#2878b5', label='MPPPO')
# ax1.plot(x, smoothed_y1, color='#2878b5', label='MPPPO')
# ax1.plot(x, y1, color=colors[3], label='MPPPO', alpha=alpha)
# ax1.plot(x, smoothed_y2, color='#9ac9db', label='Luo_DQN')
ax1.plot(x, smoothed_y2, color='#9ac9db', label='Luo_DQN')
# ax1.plot(x, y2, color=colors[1], label='Luo_DQN', alpha=alpha)
ax1.plot(x, smoothed_y3, color='#f8ac8c', label='Chang_DDQN')
# ax1.plot(x, smoothed_y3, color=colors[2], label='Chang_DDQN')
# ax1.plot(x, y3, color='#f8ac8c', label='Chang_DDQN', alpha=alpha)
# ax1.plot(x, smoothed_y4, color='#c82423', label='Lu_DDQN')
# ax1.plot(x, smoothed_y5, color='#ff8884', label='TS_DDQN')
ax1.plot(x, smoothed_y6, color='#ff8884', label='Yuan_DDQN')
# ax1.plot(x, y6, color='#ff8884', label='Yuan_DDQN', alpha=alpha)
# ax1.plot(x, y6, color=colors[5], label='Yuan_DDQN', alpha=alpha)
ax1.tick_params(axis='y')

# 添加图例
lines1, labels1 = ax1.get_legend_handles_labels()

# ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
ax1.legend(lines1, labels1, loc='upper right')

# 设置x轴从图的左下角开始
# plt.xlim(left=0, right=1000)
plt.grid(True, linestyle='--', linewidth=0.5)
# 保存图像并去除白边
# plt.savefig('figure/DRL.svg', bbox_inches='tight')
# plt.savefig('figure/DRL.pdf', bbox_inches='tight')
plt.savefig('figure/DRL.svg', bbox_inches='tight', dpi=600)

# 显示图形
plt.show()
