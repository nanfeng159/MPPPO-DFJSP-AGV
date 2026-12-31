import random

import numpy as np
import math
from public_ppo import PPO
import torch
from Yue_DDQN.yue_ppo import load_params
from Yue_DDQN.yue_Job_shop import Situation
from Instance_Generator import instance_generator
from utils.instance_gen import instance_generator1

def calculate_mean(data):
    """计算数据的平均值"""
    return sum(data) / len(data)


def calculate_variance(data):
    """计算数据的方差"""
    mean = calculate_mean(data)
    squared_diffs = [(x - mean) ** 2 for x in data]
    variance = sum(squared_diffs) / len(data)
    return variance


def calculate_standard_deviation(data):
    """计算数据的标准差"""
    variance = calculate_variance(data)
    standard_deviation = math.sqrt(variance)
    return standard_deviation


device = torch.device('cuda') if torch.cuda.is_available() \
    else torch.device('cpu')


def Test_yue(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV,
         New_insert, E_ave):
    selection_rule_agent = PPO(n_states=6, n_actions=4, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                               O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)
    actor_net, critic_net = load_params(selection_rule_agent.actor_net, selection_rule_agent.critic_net)
    selection_rule_agent.actor_net = actor_net.to(device)
    selection_rule_agent.critic_net = critic_net.to(device)
    value = []
    job_action = []
    for m in range(1):
        Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
        obs_job_last_t = np.zeros(6)
        for i in range(O_num):
            at, action_prob = selection_rule_agent.select_action(obs_job_last_t)
            if at == 0:
                at_trans = Sit.rule1()
            if at == 1:
                at_trans = Sit.rule2()
            if at == 2:
                at_trans = Sit.rule3()
            if at == 3:
                at_trans = Sit.rule4()
            Sit.scheduling(at_trans)
            obs_t = Sit.Features()
            # 状态更新
            obs_job_last_t = np.array(obs_t)
            job_action.append(at)

        total_tadiness = 0
        Job = Sit.Jobs
        End = []
        for Ji in range(len(Job)):
            End.append(max(Job[Ji].End))
            if max(Job[Ji].End) > D[Ji]:
                total_tadiness += (abs(max(Job[Ji].End) - D[Ji]))
        mean_total_tardiness = total_tadiness / J_num
        value.append(mean_total_tardiness)

        # str_job_action = ','.join(map(str, job_action))
        # with open(r'D:\资料\Algorithm\2024\dfjsp-agv\bing_picture/output1.txt', 'w') as file:
        #     # 写入转换后的字符串
        #     file.write(str_job_action)
    return calculate_mean(value), min(value), calculate_standard_deviation(value)


# Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
#         M_num=10, Total_AGV=5, New_insert=20, E_ave=50, reload_filename=r'D:\资料\Algorithm\2024\dfjsp-agv\data/DDT_1/E_ave200/110_5_3.npy')
#
# mean, min_value, std = Test_yue(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave)
# print('平均值: ' + str(mean) + ', ' + '最小值: ' + str(min_value) + ', ' + '标准差: ' + str(std))
