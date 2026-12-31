#!/usr/bin/env python

# This module helps creating Gantt from a dictionary or a text file.
# Output formats are a Matplotlib chart or a LaTeX code (using pgfgantt).

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
from matplotlib import colors as mcolors
from utils.my_utils import read_json, write_json
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False  # 字体更改后，会导致坐标轴中的部分字符无法正常显示，此时需要设置正常显示负号

colors = []

for name, hex in mcolors.cnames.items():
    colors.append(name)


def parse_data(file):
    try:
        textlist = open(file).readlines()
    except:
        return

    data = {}

    for tx in textlist:
        if not tx.startswith('#'):
            splitted_line = tx.split(',')
            machine = splitted_line[0]
            operations = []

            for op in splitted_line[1::]:
                label = op.split(':')[0].strip()
                l = op.split(':')[1].strip().split('-')
                start = int(l[0])
                end = int(l[1])
                operations.append([start, end, label])

            data[machine] = operations
    return data


def draw_chart(data, j_num):
    nb_row = len(data.keys())

    # pos = np.arange(0.5, nb_row * 0.5 + 0.5, 0.5)
    pos = np.arange(0.3, nb_row * 0.3 + 0.3, 0.3)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)

    index = 0
    max_len = []

    # color = read_json("utils/color_config")["gantt_color"]
    color = read_json(r"C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\utils/color_config")["gantt_color"]
    if len(color) < j_num:
        num_append_color = j_num - len(color)
        color += ['#' + ''.join([random.choice("0123456789ABCDEF") for _ in range(6)]) for c in
                  range(num_append_color)]
    write_json({"gantt_color": color}, r"C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\utils/color_config")

    for machine, operations in data.items():
        for op in operations:
            max_len.append(op[1])
            # c = random.choice(colors)
            job_index = int(op[2].split('-')[0])
            # 条形的y坐标值, 宽度, 条形左侧的x坐标, 条形高度, 条形对齐方式, 条形图边缘颜色, 指定条形颜色, 指定透明度  height=0.2
            # rect = ax.barh((index * 0.5) + 0.5, op[1] - op[0], left=op[0], height=0.2, align='center',
            #                edgecolor="black", color=color[round(job_index)], alpha=0.8)
            rect = ax.barh((index * 0.3) + 0.3, op[1] - op[0], left=op[0], height=0.2, align='center',
                           edgecolor="black", color=color[round(job_index)], alpha=0.8)


            # adding label
            width = int(rect[0].get_width())
            # Str = "OP_{}".format(op[2])
            Str = "{}".format(op[2])
            # Str = job_index
            xloc = op[0] + 0.50 * width
            clr = 'black'
            align = 'center'

            yloc = rect[0].get_y() + rect[0].get_height() / 2.0
            # x,y标签添加的位置,名称,水平对齐方式,垂直对齐方式,注释问文本内容的字体颜色,字体粗细,边界显示完整
            ax.text(xloc, yloc, Str, horizontalalignment=align, verticalalignment='center', color=clr, clip_on=True)
        index += 1

    # ax.set_ylim(ymin=-0.1, ymax=nb_row * 0.5 + 0.5) #设置y轴的数值范围(上限,下限)

    ax.grid(color='gray', linestyle=':')   #添加一个灰色的网格，并采用虚线的样式。
    ax.set_xlim(0, max(10, max(max_len)+1)) #设置x轴的数值范围。

    labelsx = ax.get_xticklabels() #图中X轴上的刻度线标签
    plt.setp(labelsx, rotation=0, fontsize=10)  #设置图的X轴上的刻度线标签的属性,旋转参数设置刻度线标签的旋转角度,值为0意味着标签是水平的，而90是垂直的

    locsy, labelsy = plt.yticks(pos, data.keys()) #一个刻度线位置的列表和一个代表刻度线标签的文本对象的列表。
    plt.setp(labelsy, fontsize=12)

    font = font_manager.FontProperties(size='small')
   # ax.legend(loc=1, prop=font) #loc=1用于将图例置于绘图的右上角。

    ax.invert_yaxis() #反转绘图的Y轴

    # plt.title("Flexible Job Shop Solution")
    plt.title("DFJCSP-T调度甘特图")
    # plt.title("FJCSP-T调度甘特图")
    # 在 x=15 和 x=26 处画两条垂直的红线
    ax.axvline(x=12, color='red', linestyle='--')
    ax.text(12 + 4, 0.19, '到达时间:%s' % (12), ha='center', va='bottom', color='r')
    ax.axvline(x=32, color='red', linestyle='--')
    ax.text(32 + 4, 0.19, '到达时间:%s' % (32), ha='center', va='bottom', color='r')

    # ax.axvline(max(max_len), color='r', linestyle='--')  # 添加完工时间线
    # ax.text(max(max_len) + 1, 0.11, '完工时间:%s' % (max(max_len)), ha='center', va='bottom', color='r')

    plt.savefig(r'C:\Users\建茹\Desktop\dfjsp-agv\dfjsp-agv\figure/DFJSP.svg',bbox_inches='tight')
    # plt.savefig(r'C:\Users\qhk\Desktop\大论文\图\第二章/FJSP-T.svg',bbox_inches='tight')
    plt.show()


def export_latex(data):
    max_len = []
    head = """
\\noindent\\resizebox{{\\textwidth}}{{!}}{{
\\begin{{tikzpicture}}[x=.5cm, y=1cm]
\\begin{{ganttchart}}{{1}}{{{}}}
[vgrid, hgrid]{{{}}}
\\gantttitle{{Flexible Job Shop Solution}}{{{}}} \\\\
\\gantttitlelist{{1,...,{}}}{{1}} \\\\
"""
    footer = """
\\end{ganttchart}
\\end{tikzpicture}}\n
    """
    body = ""
    for machine, operations in sorted(data.items()):
        counter = 0
        for op in operations:
            max_len.append(op[1])
            label = "O$_{{{}}}$".format(op[2].replace('-', ''))
            body += "\\Dganttbar{{{}}}{{{}}}{{{}}}{{{}}}".format(machine, label, op[0]+1, op[1])
            if counter == (len(operations) - 1):
                body += "\\\\ \n"
            else:
                body += "\n"
            counter += 1

    lenM = max(10, max(max_len))
    print(head.format(lenM, lenM, lenM, lenM))
    print(body)
    print(footer)


if __name__ == '__main__':
    fname = r"test.txt"
    draw_chart(parse_data(fname))
