import matplotlib.pyplot as plt
import numpy as np

def exponential_smoothing(data, alpha):
    """
    对数据进行指数平滑。

    参数:
    - data: 原始数据
    - alpha: 平滑因子，通常在 0 和 1 之间

    返回:
    - 平滑后的数据
    """
    smoothed_data = [data[0]]  # 初始化第一个值
    for i in range(1, len(data)):
        smoothed_data.append(alpha * data[i] + (1 - alpha) * smoothed_data[-1])
    return np.array(smoothed_data)

# 加载数据
data = np.load('train_data/data.npy')
x = [i for i in range(len(data))]

# 设置平滑因子 alpha
alpha = 0.05  # 可以根据需要调整

# 进行指数平滑
smoothed_data = exponential_smoothing(data, alpha)

# 绘制原始数据和平滑后的数据
plt.figure(figsize=(10, 6))
plt.plot(x, data, label='Original Data', color='blue', alpha=0.7)
plt.plot(x, smoothed_data, label='Smoothed Data', color='red', linestyle='--')
plt.legend()
plt.xlabel('Index')
plt.ylabel('Value')
plt.title('Data with Exponential Smoothing')
plt.show()




