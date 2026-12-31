import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. 全局字体与样式配置 (Times New Roman & 大字号)
# ==========================================
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 14})  # 全局基础字号

# ==========================================
# 2. 配置文件路径
# ==========================================
path1 = 'results/E_ave_50/m_num_10/new_insert_50/train_result1.csv'  # 本文方法 MPPPO
path2 = 'Luo_DQN/train_data/train_result.csv'
path3 = 'Chang_DDQN/train_data/train_result.csv'
path6 = 'results/E_ave_200/m_num_10/new_insert_20/train_result.csv'  # Yuan_DDQN

# 新增的两个审稿人要求的基线实验路径
path_sa = 'results_SA_PPO/E_ave_200/m_num_10/new_insert_20/train_result1.csv'
path_e2e = 'results_E2E_MAPPO/E_ave_200/m_num_10/new_insert_20/train_result1.csv'

# ==========================================
# 3. 读取数据与对齐处理
# ==========================================
n = 2300 # 最大截断行数
data1 = pd.read_csv(path1, nrows=n)
data2 = pd.read_csv(path2, nrows=n)
data3 = pd.read_csv(path3, nrows=n)
data6 = pd.read_csv(path6, nrows=n)

# 自动读取新增的实验数据（即使行数不够 n，也会有多少读多少，不引发报错）
data_sa = pd.read_csv(path_sa, nrows=n)
data_e2e = pd.read_csv(path_e2e, nrows=n)

# 修复 SettingWithCopyWarning 的数据调整函数
def adjust(data, start_row, data_series):
    end_row = len(data)
    if start_row < end_row:
        # 使用 .values 直接修改底层 numpy 数组，彻底避免 Pandas 切片视图警告
        data_series.values[start_row:end_row] -= 200

def adjust1(data, start_row, data_series):
    end_row = len(data)
    if start_row < end_row:
        data_series.values[start_row:end_row] -= 70

# 【核心修复】：为每个算法独立分配其文件内对应的 X 轴和 Y 轴，彻底解决维度不匹配问题
x1 = data1.iloc[:, 0]
y1 = data1.iloc[:, 2].copy()  # 使用 .copy() 确保数据独立

x2 = data2.iloc[:, 0]
y2 = data2.iloc[:, 2].copy()
adjust(data2, 0, y2)

x3 = data3.iloc[:, 0]
y3 = data3.iloc[:, 2].copy()
adjust(data3, 0, y3)

x6 = data6.iloc[:, 0]
y6 = data6.iloc[:, 2].copy()
adjust1(data6, 1000, y6)

# 为新增实验独立提取各自的 X 和 Y 轴，允许它们长度不同（如 2277 轮）
x_sa = data_sa.iloc[:, 0]
y_sa = data_sa.iloc[:, 2].copy()

x_e2e = data_e2e.iloc[:, 0]
y_e2e = data_e2e.iloc[:, 2].copy()

# ==========================================
# 4. 指数平滑处理
# ==========================================
def exponential_smoothing(data, alpha):
    smoothed_data = [data[0]]
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return smoothed_data

alpha_value = 0.03  # 平滑系数
smoothed_y1 = exponential_smoothing(y1, alpha_value)
smoothed_y2 = exponential_smoothing(y2, alpha_value)
smoothed_y3 = exponential_smoothing(y3, alpha_value)
smoothed_y6 = exponential_smoothing(y6, alpha_value)

# 对新增的实验曲线进行独立的平滑处理
smoothed_y_sa = exponential_smoothing(y_sa, alpha_value)
smoothed_y_e2e = exponential_smoothing(y_e2e, alpha_value)

# ==========================================
# 5. 绘制核心高画质对比图
# ==========================================
fig, ax1 = plt.subplots(figsize=(11, 7))  # 稍微拉大画布保证不拥挤

# 设置坐标轴英文标签与字号
ax1.set_xlabel('Episode', fontsize=16, labelpad=10)
ax1.set_ylabel('Mean Tardiness', fontsize=16, labelpad=10)

# 绘制原有的 4 条经典 DRL 算法线（使用各自匹配的 x 轴）
ax1.plot(x1, smoothed_y1, color='#2878b5', label='Proposed MPPPO', linewidth=3.0)  # 加粗你的方法
ax1.plot(x2, smoothed_y2, color='#9ac9db', label='Luo_DQN', linewidth=2.0)
ax1.plot(x3, smoothed_y3, color='#f8ac8c', label='Chang_DDQN', linewidth=2.0)
ax1.plot(x6, smoothed_y6, color='#ff8884', label='Yuan_DDQN', linewidth=2.0)

# 绘制新增的 2 条 MARL 基线线（使用它们各自专属的 x_sa 和 x_e2e，即使长度是 2277 也能完美兼容！）
ax1.plot(x_sa, smoothed_y_sa, color='#9467bd', label='SA-PPO (Composite Rules)', linewidth=2.0)
ax1.plot(x_e2e, smoothed_y_e2e, color='#7f7f7f', label='Standard E2E-MAPPO', linewidth=2.0)

# 调整坐标轴刻度数字的字号
ax1.tick_params(axis='both', which='major', labelsize=14)

# 提取并美化图例
lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc='upper right', fontsize=12, frameon=True, shadow=False)

# 彻底去掉背景中的网格虚线，保持绝对纯净和整洁
plt.grid(False)

# 保存高度清矢量图及图片格式，自动去除白边
plt.savefig('figure/DRL.pdf', bbox_inches='tight')
plt.savefig('figure/DRL.svg', bbox_inches='tight', dpi=600)
plt.savefig('figure/DRL.png', bbox_inches='tight', dpi=1000)

# 渲染图像
plt.show()