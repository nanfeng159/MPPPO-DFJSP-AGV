import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# 统一设置字体大小
plt.rcParams.update({'font.size': 14}) # 全局字体大小
mpl.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 配置文件路径
# ==========================================
path1 = 'results/E_ave_200/m_num_10/new_insert_20/train_result1.csv'
path2 = 'results_resblock/E_ave_200/m_num_10/new_insert_20/train_result1.csv'
path3 = 'results_noise/E_ave_200/m_num_10/new_insert_20/train_result1.csv'
path4 = 'results/E_ave_50/m_num_10/new_insert_50/train_result1.csv'

# ==========================================
# 2. 读取数据与平滑处理
# ==========================================
nrows_num = 2000
data1 = pd.read_csv(path1, nrows=nrows_num)
data2 = pd.read_csv(path2, nrows=nrows_num)
data3 = pd.read_csv(path3, nrows=nrows_num)
data4 = pd.read_csv(path4, nrows=nrows_num)

x = data1.iloc[:, 0]

def exponential_smoothing(data, alpha):
    smoothed_data = [data[0]]
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return smoothed_data

alpha = 0.05
# 平滑数据
y_tard = [data1.iloc[:, 2], data2.iloc[:, 2], data3.iloc[:, 2], data4.iloc[:, 2]]
y_rew = [data1.iloc[:, 3], data2.iloc[:, 3], data3.iloc[:, 3], data4.iloc[:, 3]]

smooth_tard = [exponential_smoothing(list(y), alpha) for y in y_tard]
smooth_rew = [exponential_smoothing(list(y), alpha) for y in y_rew]

# ==========================================
# 3. 颜色与标签配置 (英文)
# ==========================================
colors = ['#82B0D2', '#A8D08D', '#FFB570', '#FA7F6F']
labels = [
    'Base PPO',
    'MPPPO w/o Colored Noise',
    'MPPPO w/o ResBlock',
    'MPPPO'
]

# ==========================================
# 4. 绘制图表一：Mean Tardiness
# ==========================================
plt.figure(figsize=(10, 6))

for i in range(4):
    sns.lineplot(x=x, y=y_tard[i], color=colors[i], alpha=0.15) # 浅色原始线
for i in range(4):
    sns.lineplot(x=x, y=smooth_tard[i], color=colors[i], label=labels[i], linewidth=2.5)

plt.xlabel('Episode', fontsize=16)
plt.ylabel('Mean Tardiness', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(loc='upper right', fontsize=12, frameon=True)
plt.grid(False)

plt.savefig('figure/delay_time_ablation.pdf', bbox_inches='tight')
plt.savefig('figure/delay_time_ablation.png', bbox_inches='tight', dpi=1000)
plt.show()

# ==========================================
# 5. 绘制图表二：Reward
# ==========================================
plt.figure(figsize=(10, 6))

for i in range(4):
    sns.lineplot(x=x, y=y_rew[i], color=colors[i], alpha=0.15)
for i in range(4):
    sns.lineplot(x=x, y=smooth_rew[i], color=colors[i], label=labels[i], linewidth=2.5)

plt.xlabel('Episode', fontsize=16)
plt.ylabel('Reward', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(loc='lower right', fontsize=12, frameon=True)
plt.grid(False)

plt.savefig('figure/reward_ablation.pdf', bbox_inches='tight')
plt.savefig('figure/reward_ablation.png', bbox_inches='tight', dpi=1000)
plt.show()