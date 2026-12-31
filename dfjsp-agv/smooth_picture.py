# import seaborn as sns
# import pandas as pd
# import matplotlib.pyplot as plt
# from pylab import mpl
#
# mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
# mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号
#
# path = 'results/E_ave_200/m_num_10/new_insert_20/train_result.csv'
#
# data = pd.read_csv(path, nrows=8000)
#
# x = data.iloc[:, 0]  # 第1列，即'episode'
# y = data.iloc[:, 2]
# y1 = data.iloc[:, 3]
#
#
# # 指数平滑函数
# def exponential_smoothing(data, alpha):
#     smoothed_data = [data[0]]
#     for i in range(1, len(data)):
#         smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
#     return smoothed_data
#
#
# # 使用指数平滑
# alpha = 0.05  # 调整 alpha 来控制平滑程度
# smoothed_y1 = exponential_smoothing(y, alpha)
# smoothed_y2 = exponential_smoothing(y1, alpha)
#
# # 设置图形大小
# plt.figure(figsize=(10, 6))
# # 绘制原始折线图
# sns.lineplot(x=x, y=y, color='#FF8884', label='原始数据', alpha=0.3)  # 卡其色
# # sns.lineplot(x=x, y=y1, color='#FF8884', label='原始数据', alpha=0.3)
#
# # 绘制平滑曲线
# sns.lineplot(x=x, y=smoothed_y1, color='#2F7FC1', label='平滑数据')
# # sns.lineplot(x=x, y=smoothed_y2, color='#2F7FC1', label='平滑数据')
#
# # 添加图例
# plt.legend(loc='upper right')
#
# # 添加标题和标签
# plt.xlabel('轮次')
# plt.ylabel('平均延迟时间')
# # plt.ylabel('奖励')
#
# # 设置x轴从图的左下角开始
# # plt.xlim(left=0, right=8000)
#
# # 保存图像并去除白边
# # plt.savefig('figure/trad.svg', bbox_inches='tight')
# # plt.savefig('figure/reward.svg', bbox_inches='tight')
#
# # 显示图形
# plt.show()

# import seaborn as sns
# import pandas as pd
# import matplotlib.pyplot as plt
# from pylab import mpl
#
# mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
# mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号
#
# # path = 'results/E_ave_200/m_num_10/new_insert_20/train_result.csv'
# path = 'results/E_ave_200/m_num_10/new_insert_20/train_result.csv'
# # data = pd.read_csv(path)
# data = pd.read_csv(path, nrows=5000)
# # data = pd.read_csv(path)
#
# x = data.iloc[:, 0]  # 第1列，即'episode'
# y = data.iloc[:, 2]
# y1 = data.iloc[:, 3]
#
#
# # 指数平滑函数
# def exponential_smoothing(data, alpha):
#     smoothed_data = [data[0]]
#     for i in range(1, len(data)):
#         smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
#     return smoothed_data
#
#
# # 使用指数平滑
# alpha = 0.05  # 调整 alpha 来控制平滑程度
# smoothed_y1 = exponential_smoothing(y, alpha)
# smoothed_y2 = exponential_smoothing(y1, alpha)
#
# # 设置图形大小
# fig, ax1 = plt.subplots(figsize=(10, 6))
#
# # 绘制第一个y轴的折线图
# ax1.set_xlabel('轮次')
# ax1.set_ylabel('平均延迟时间')
# # ax1.plot(x, y, color='#FF8884', label='原始平均超期时间', alpha=0.3)
# ax1.plot(x, y, color='#FF8884', label='原始数据', alpha=0.3)
# # ax1.plot(x, smoothed_y1, color='#2F7FC1', label='平滑平均超期时间')
# ax1.plot(x, smoothed_y1, color='#2F7FC1', label='平滑数据')
# ax1.tick_params(axis='y')
#
# # 创建第二个y轴并绘制折线图
# ax2 = ax1.twinx()
# ax2.set_ylabel('奖励')
# # ax2.plot(x, y1, color='#FF8884', label='原始奖励', alpha=0.3)
# ax2.plot(x, y1, color='#FF8884', alpha=0.3)
# # ax2.plot(x, smoothed_y2, color='#2F7FC1', label='平滑奖励')
# ax2.plot(x, smoothed_y2, color='#2F7FC1')
# ax2.tick_params(axis='y')
#
# # 添加图例
# lines1, labels1 = ax1.get_legend_handles_labels()
# lines2, labels2 = ax2.get_legend_handles_labels()
# # ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
# ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
#
# # 设置x轴从图的左下角开始
# # plt.xlim(left=0, right=1000)
#
# # 保存图像并去除白边
# # plt.savefig('figure/train.svg', bbox_inches='tight')
#
# # 显示图形
# plt.show()


import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from pylab import mpl

# 设置中文字体
mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False

# 读取数据
path1 = 'results/E_ave_200/m_num_10/new_insert_20/train_result1.csv'
path = 'results/E_ave_50/m_num_10/new_insert_50/train_result1.csv'
data = pd.read_csv(path, nrows=3000)

data1 = pd.read_csv(path1, nrows=3000)

x = data.iloc[:, 0]  # 第1列: episode
y = data.iloc[:, 2]  # 第3列: 平均延迟时间
y1 = data.iloc[:, 3]  # 第4列: 奖励

x1 = data1.iloc[:, 0]
y2 = data1.iloc[:, 2]
y3 = data1.iloc[:, 3]

# 指数平滑函数
def exponential_smoothing(data, alpha):
    smoothed_data = [data[0]]
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return smoothed_data

# 平滑数据
alpha = 0.05
smoothed_y1 = exponential_smoothing(y, alpha)
smoothed_y2 = exponential_smoothing(y1, alpha)

smoothed_y3 = exponential_smoothing(y2, alpha)
smoothed_y4 = exponential_smoothing(y3, alpha)

# 绘制第一个图：平均延迟时间和其平滑数据
plt.figure(figsize=(10, 6))
sns.lineplot(x=x, y=y, color='#FF8884', label='有残差块和有色噪声的MPPPO', alpha=0.3)    # #FF8884
# sns.lineplot(x=x, y=y, color='#FF8884', label='MPPPO with residual block and colored noise', alpha=0.3)
sns.lineplot(x=x, y=smoothed_y1, color='#2F7FC1', label='有残差块和有色噪声的MPPPO平滑线')  # #2F7FC1
# sns.lineplot(x=x, y=smoothed_y1, color='#2F7FC1', label='MPPPO smoothing with residual block and colored noise')

sns.lineplot(x=x1, y=y2, color='#82B0D2', label='无残差块和有色噪声的MPPPO', alpha=0.3)   # #82B0D2
# sns.lineplot(x=x1, y=y2, color='#82B0D2', label='MPPPO without residual block and with colored noise', alpha=0.3)
sns.lineplot(x=x1, y=smoothed_y3, color='#FA7F6F', label='无残差块和有色噪声的MPPPO平滑线')  # #FA7F6F
# sns.lineplot(x=x1, y=smoothed_y3, color='#FA7F6F', label='MPPPO smoothing without residual block and with colored noise')


plt.xlabel('轮次')
# plt.xlabel('Episode')
plt.ylabel('平均拖期时间')
# plt.ylabel('MT')
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', linewidth=0.5)
# 保存图像并去除白边
# plt.savefig('figure/delay_time.svg', bbox_inches='tight', dpi=600)
# plt.savefig('figure/delay_time.pdf', bbox_inches='tight')
plt.savefig('figure/delay_time.png', bbox_inches='tight', dpi=1000)

# 显示第一个图
plt.show()


# 绘制第二个图：奖励和其平滑数据
plt.figure(figsize=(10, 6))
sns.lineplot(x=x, y=y1, color='#FF8884', label='有残差块和有色噪声的MPPPO奖励', alpha=0.3)
# sns.lineplot(x=x, y=y1, color='#FF8884', label='MPPPO with residual block and colored noise', alpha=0.3)
sns.lineplot(x=x, y=smoothed_y2, color='#2F7FC1', label='有残差块和有色噪声的奖励平滑线')
# sns.lineplot(x=x, y=smoothed_y2, color='#2F7FC1', label='MPPPO smoothing with residual block and colored noise')

sns.lineplot(x=x, y=y3, color='#82B0D2', label='无残差块和有色噪声的MPPPO奖励', alpha=0.3)
# sns.lineplot(x=x, y=y3, color='#82B0D2', label='MPPPO without residual block and with colored noise', alpha=0.3)
sns.lineplot(x=x, y=smoothed_y4, color='#FA7F6F', label='无残差块和有色噪声的奖励平滑线')
# sns.lineplot(x=x, y=smoothed_y4, color='#FA7F6F', label='MPPPO smoothing without residual block and with colored noise')

plt.xlabel('轮次')
# plt.xlabel('Episode')
plt.ylabel('奖励')
# plt.ylabel('Reward')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', linewidth=0.5)
# 保存图像并去除白边
# plt.savefig('figure/reward.svg', bbox_inches='tight', dpi=600)
# plt.savefig('figure/reward.pdf', bbox_inches='tight')
plt.savefig('figure/reward.png', bbox_inches='tight', dpi=1000)

# 显示第二个图
plt.show()
