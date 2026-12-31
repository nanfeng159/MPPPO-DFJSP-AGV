import os
import numpy as np
import re
from Job_shop import Situation
from PPO import handle_rule

# 指定文件夹路径
folder_path = 'data/DDT_1.5/E_ave200/'

# 使用os.listdir或os.walk获取文件夹中所有文件
npy_files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]


def sort_key(filename):
    base_name = os.path.splitext(filename)[0]
    # 使用正则表达式找到开头的连续数字
    match = re.match(r'^\d+', base_name)
    if match:
        # 返回找到的数字作为整数
        return int(match.group())
    else:
        # 如果没有找到数字，返回一个大值，这样它会在排序中排在后面
        return float('inf')


# 排序文件名
sorted_filenames = sorted(npy_files, key=sort_key)

action = [[2, 1, 0], [2, 1, 1], [2, 3, 0], [2, 3, 1], [3, 1, 0], [3, 1, 1], [3, 3, 0], [3, 3, 1]]
# action = [[3, 1, 0], [3, 1, 1], [3, 3, 0], [3, 3, 1]]


example = [sorted_filenames[2], sorted_filenames[5], sorted_filenames[8]]

def Test():
    for h in range(len(action)):
        mean_tard = []
        # h = 0
        for npy_file in sorted_filenames:
            file_path = os.path.join(folder_path, npy_file)
            Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV = np.load(
                file_path, allow_pickle=True)
            value = []
            for m in range(10):
                Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
                # 创建规则函数映射
                job_rule_mapping = {
                    0: Sit.job_rule1,
                    1: Sit.job_rule2,
                    2: Sit.job_rule3,
                    3: Sit.job_rule4,
                }
                mac_rule_mapping = {
                    0: Sit.machine_rule1,
                    1: Sit.machine_rule2,
                    2: Sit.machine_rule3,
                    3: Sit.machine_rule4,
                    4: Sit.machine_rule5,
                }
                agv_rule_mapping = {
                    0: Sit.agv_rule1,
                    1: Sit.agv_rule2,
                    2: Sit.agv_rule3,
                    3: Sit.agv_rule4,
                    4: Sit.agv_rule5,
                }
                for i in range(O_num):
                    action_job = action[h][0]
                    action_mac = action[h][1]
                    action_agv = action[h][2]
                    # 使用handle_rule函数来简化逻辑并增加健壮性
                    job_i = handle_rule(action_job, job_rule_mapping)
                    mac_i = handle_rule(action_mac, mac_rule_mapping, Job_i=job_i)
                    agv_i = handle_rule(action_agv, agv_rule_mapping, Job_i=job_i, Machine=mac_i)
                    Sit.scheduling(job_i, mac_i, agv_i)
                total_tadiness = 0
                Job = Sit.Jobs
                End = []
                for Ji in range(len(Job)):
                    End.append(max(Job[Ji].End))
                    if max(Job[Ji].End) > D[Ji]:
                        total_tadiness += (abs(max(Job[Ji].End) - D[Ji]))
                mean_total_tardiness = total_tadiness / J_num
                value.append(mean_total_tardiness)
            # mean_tard.append(max(value))
            mean_tard.append(sum(value)/len(value))
        print('第{}个规则'.format(h+1))
        print(mean_tard)


# print(Test())
Test()
