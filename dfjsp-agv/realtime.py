import matplotlib.pyplot as plt
import numpy as np

# ================= 1. 全局字体与绘图设置 =================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'stix'  # 使用 LaTeX 风格的数学字体

# 共用的 X 轴标签
x_labels = [
    r'$5 \times 3 \times 20$',
    r'$5 \times 3 \times 50$',
    r'$5 \times 3 \times 100$',
    r'$10 \times 5 \times 20$',
    r'$10 \times 5 \times 50$',
    r'$10 \times 5 \times 100$',
    r'$20 \times 10 \times 20$',
    r'$20 \times 10 \times 50$',
    r'$20 \times 10 \times 100$'
]
x = np.arange(len(x_labels))


# 一个通用的绘图函数，方便复用
def plot_latency_figure(mpppo_t, yuan_t, luo_t, chang_t, lambda_val, filename_suffix):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)

    # 绘制折线
    ax.plot(x, mpppo_t, label='MPPPO', color='#E41A1C', marker='*', markersize=6,
            linewidth=1.8, linestyle='-', zorder=4)
    ax.plot(x, yuan_t, label='Yuan_DDQN', color='#4DAF4A', marker='D', markersize=4.5,
            linewidth=1.2, linestyle='--', zorder=3)
    ax.plot(x, luo_t, label='Luo_DQN', color='#984EA3', marker='^', markersize=4.5,
            linewidth=1.2, linestyle='-.', zorder=2)
    ax.plot(x, chang_t, label='Chang_DDQN', color='#FF7F00', marker='o', markersize=4.5,
            linewidth=1.2, linestyle=':', zorder=1)

    # 样式修饰
    ax.set_xlabel(r'Problem Scale ($m \times a \times n_{new}$)', fontsize=8, fontweight='bold', labelpad=8)
    ax.set_ylabel('Decision Time (ms)', fontsize=8, fontweight='bold')

    # 左上角参数文本框
    props = dict(boxstyle='round,pad=0.4', facecolor='#F8F9FA', alpha=0.9, edgecolor='#CCCCCC')
    ax.text(0.03, 0.95, rf'Condition: $\lambda_{{new}}={lambda_val}$', transform=ax.transAxes,
            fontsize=8, fontweight='bold', verticalalignment='top', bbox=props, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8, rotation=0, ha='center')
    plt.yticks(fontsize=7)

    # 图例设置
    legend = ax.legend(loc='upper left', bbox_to_anchor=(0.015, 0.82), fontsize=9,
                       frameon=True, shadow=False, edgecolor='gray')
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()

    # 保存图片
    plt.savefig(f'Latency_vs_Scale_{filename_suffix}.pdf', format='pdf', bbox_inches='tight')
    plt.savefig(f'Latency_vs_Scale_{filename_suffix}.png', format='png', dpi=300, bbox_inches='tight')
    plt.show()


# ================= 2. 绘制 λ_new = 100 =================
print("正在生成 Lambda_new = 100 的图表...")
mpppo_100 = [14.54, 52.09, 199.85, 17.66, 67.62, 238.24, 38.04, 118.37, 439.38]
yuan_100 = [14.28, 55.36, 198.73, 22.42, 74.40, 238.62, 49.71, 149.34, 470.89]
luo_100 = [16.29, 61.72, 214.81, 27.75, 90.48, 288.14, 63.03, 186.26, 563.60]
chang_100 = [23.08, 89.45, 309.52, 36.23, 120.39, 389.71, 83.22, 239.72, 717.69]

plot_latency_figure(mpppo_100, yuan_100, luo_100, chang_100, lambda_val=100, filename_suffix='Lambda100')

# ================= 3. 绘制 λ_new = 200 =================
print("正在生成 Lambda_new = 200 的图表...")
mpppo_200 = [12.71, 50.26, 176.67, 22.09, 69.42, 265.41, 33.54, 128.56, 412.45]
yuan_200 = [12.47, 51.04, 176.38, 22.45, 67.86, 261.80, 45.06, 156.17, 406.90]
luo_200 = [16.01, 56.83, 186.81, 27.34, 89.50, 291.75, 60.50, 196.18, 506.30]
chang_200 = [20.38, 79.00, 274.51, 38.10, 108.22, 367.79, 71.13, 229.61, 591.19]

plot_latency_figure(mpppo_200, yuan_200, luo_200, chang_200, lambda_val=200, filename_suffix='Lambda200')