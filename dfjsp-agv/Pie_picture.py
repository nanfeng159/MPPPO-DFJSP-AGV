import matplotlib.pyplot as plt
from collections import Counter
from matplotlib import font_manager

# ==========================================
# 字体设置：设置为 Times New Roman
# ==========================================
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False

# ==========================================
# 路径与数据配置
# ==========================================
file_names = ['bing_picture/output1.txt', 'bing_picture/output2.txt', 'bing_picture/output3.txt']
labels_dicts = [
    {0: 'rule1_o', 1: 'rule2_o', 2: 'rule3_o', 3: 'rule4_o'},
    {0: 'rule1_m', 1: 'rule2_m', 2: 'rule3_m', 3: 'rule4_m', 4: 'rule5_m'},
    {0: 'rule1_v', 1: 'rule2_v', 2: 'rule3_v', 3: 'rule4_v', 4: 'rule5_v'}
]

colors_dicts = [
    {1: '#eea599', 0: '#fac795', 2: '#ffe9be', 3: '#e3ede0'},
    {1: '#eea599', 0: '#fac795', 2: '#ffe9be', 3: '#e3ede0', 4: '#abd3e1'},
    {1: '#eea599', 0: '#fac795', 2: '#ffe9be', 3: '#e3ede0', 4: '#abd3e1'}
]

class_dict = {0: 'Job Selection Distribution', 1: 'Machine Selection Distribution', 2: 'AGV Selection Distribution'}

all_data = []
for file_name in file_names:
    with open(file_name, 'r') as file:
        data = [int(item) for item in file.read().strip().split(',')]
        all_data.append(data)

# ==========================================
# 绘图：增大画布与字体
# ==========================================
fig, axs = plt.subplots(1, 3, figsize=(16, 8)) # 增大整体画布

for i, data in enumerate(all_data):
    counter = Counter(data)
    labels, values = zip(*counter.items())
    colors = [colors_dicts[i][label] for label in labels]

    # 设置饼图内字体
    wedges, texts, autotexts = axs[i].pie(
        values, colors=colors, startangle=140, autopct='%1.1f%%',
        wedgeprops=dict(width=0.4, edgecolor='w'), pctdistance=0.8,
        textprops={'fontsize': 24, 'fontname': 'Times New Roman'}
    )

    # 设置标题字体
    axs[i].set_title(class_dict[i], fontsize=26, fontweight='bold', fontname='Times New Roman', pad=12)

    # 设置图例字体
    legend_labels = [labels_dicts[i][label] for label in labels]
    axs[i].legend(
        legend_labels, loc="upper center", bbox_to_anchor=(0.5, -0.05),
        fontsize=20, ncol=2, frameon=True
    )

plt.tight_layout()
# 建议保存为 PDF 矢量图，文字缩放不会失真
# plt.savefig('figure/pie_picture.pdf', bbox_inches='tight')
plt.show()