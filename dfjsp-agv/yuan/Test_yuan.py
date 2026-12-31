import numpy as np
import math
import time
import torch
from public_ppo import PPO
from yuan.yuan_ppo import load_params
from yuan.yuan_Job_shop import Situation
from Instance_Generator import instance_generator


def calculate_mean(data):
    return sum(data) / len(data) if data else 0


def calculate_variance(data):
    if len(data) <= 1: return 0
    mean = calculate_mean(data)
    squared_diffs = [(x - mean) ** 2 for x in data]
    return sum(squared_diffs) / len(data)


def calculate_standard_deviation(data):
    return math.sqrt(calculate_variance(data))


device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def Test_yuan(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert,
              E_ave):
    selection_rule_agent = PPO(n_states=5, n_actions=6, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                               O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)
    actor_net, critic_net = load_params(selection_rule_agent.actor_net, selection_rule_agent.critic_net)
    selection_rule_agent.actor_net = actor_net.to(device)
    selection_rule_agent.critic_net = critic_net.to(device)

    value = []
    step_times = []
    for m in range(10):
        Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
        obs_job_last_t = np.zeros(5)

        # --- 核心计时开始 ---
        start_time = time.perf_counter()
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
            if at == 4:
                at_trans = Sit.rule5()
            if at == 5:
                at_trans = Sit.rule6()
            Sit.scheduling(at_trans)
            obs_t = Sit.Features()
            obs_job_last_t = np.array(obs_t)

        end_time = time.perf_counter()
        # --- 核心计时结束 ---

        avg_step_time_ms = ((end_time - start_time) / O_num) * 1000
        step_times.append(avg_step_time_ms)

        total_tadiness = 0
        Job = Sit.Jobs
        End = []
        for Ji in range(len(Job)):
            End.append(max(Job[Ji].End))
            if max(Job[Ji].End) > D[Ji]:
                total_tadiness += (abs(max(Job[Ji].End) - D[Ji]))
        mean_total_tardiness = total_tadiness / J_num
        value.append(mean_total_tardiness)

    return calculate_mean(value), min(value), calculate_standard_deviation(value), calculate_mean(step_times)