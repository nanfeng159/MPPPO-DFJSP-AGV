import pandas as pd
import matplotlib.pyplot as plt
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号

path = r'D:\资料\Algorithm\2024\dfjsp-agv\yuan\train_data\train_result.csv'
# data = pd.read_csv(path)
data = pd.read_csv(path, nrows=2500)
# data = pd.read_csv(path)



x = data.iloc[:, 0]  # 第1列，即'episode'
y = data.iloc[:, 2]
# 从第500行开始，每个数据减100
start_row = 0
end_row = len(data)
# 确保 start_row 不超过数据长度
if start_row < end_row:
    y.iloc[start_row:end_row] -= 200
y1 = data.iloc[:, 3]


# 指数平滑函数
def exponential_smoothing(data, alpha):
    smoothed_data = [data[0]]
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return smoothed_data


# 使用指数平滑
alpha = 0.1  # 调整 alpha 来控制平滑程度
smoothed_y1 = exponential_smoothing(y, alpha)
smoothed_y2 = exponential_smoothing(y1, alpha)

# 设置图形大小
fig, ax1 = plt.subplots(figsize=(10, 6))

# 绘制第一个y轴的折线图
ax1.set_xlabel('轮次')
ax1.set_ylabel('平均延迟时间')
# ax1.plot(x, y, color='#FF8884', label='原始平均超期时间', alpha=0.3)
ax1.plot(x, y, color='#FF8884', label='原始数据', alpha=0.3)
# ax1.plot(x, smoothed_y1, color='#2F7FC1', label='平滑平均超期时间')
ax1.plot(x, smoothed_y1, color='#2F7FC1', label='平滑数据')
ax1.tick_params(axis='y')


# 添加图例
lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc='center right')



# 显示图形
plt.show()