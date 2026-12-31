import numpy as np
import time  # 新增：用于精确计时
from Instance_Generator import instance_generator
from Job_shop import Situation
# from PPO import PPO, handle_rule
from PPO_noisy import PPO, handle_rule
from gantt import draw_chart
import math


def calculate_mean(data):
    """计算数据的平均值"""
    return sum(data) / len(data) if len(data) > 0 else 0


def calculate_variance(data):
    """计算数据的方差"""
    if len(data) <= 1: return 0
    mean = calculate_mean(data)
    squared_diffs = [(x - mean) ** 2 for x in data]
    variance = sum(squared_diffs) / len(data)
    return variance


def calculate_standard_deviation(data):
    """计算数据的标准差"""
    variance = calculate_variance(data)
    standard_deviation = math.sqrt(variance)
    return standard_deviation


def Test(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert,
         E_ave):
    # M_num = 10
    Job_selection_rule_agent = PPO(n_states=8, n_actions=4, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                   O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num)
    Machine_selection_rule_agent = PPO(n_states=8, n_actions=5, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                       O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num)
    AGV_selection_rule_agent = PPO(n_states=8, n_actions=5, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                   O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num)

    Job_selection_rule_agent.load_params1()
    Machine_selection_rule_agent.load_params2()
    AGV_selection_rule_agent.load_params3()
    value = []

    # 新增：用于记录每步决策时间
    step_times = []

    job_action = []
    mac_action = []
    agv_action = []
    for m in range(1):
        Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
        # 创建规则函数映射
        job_rule_mapping = {0: Sit.job_rule1, 1: Sit.job_rule2, 2: Sit.job_rule3, 3: Sit.job_rule4}
        mac_rule_mapping = {0: Sit.machine_rule1, 1: Sit.machine_rule2, 2: Sit.machine_rule3, 3: Sit.machine_rule4,
                            4: Sit.machine_rule5}
        agv_rule_mapping = {0: Sit.agv_rule1, 1: Sit.agv_rule2, 2: Sit.agv_rule3, 3: Sit.agv_rule4, 4: Sit.agv_rule5}

        # 重置状态为 0
        obs_job_last_t = np.zeros(4)
        obs_job_t = np.zeros(4)
        v_job = obs_job_t - obs_job_last_t
        obs_job_now = np.concatenate((obs_job_t, v_job))

        obs_mac_last_t = np.zeros(4)
        obs_mac_t = np.zeros(4)
        v_mac = obs_mac_t - obs_mac_last_t
        obs_mac_now = np.concatenate((obs_mac_t, v_mac))

        obs_agv_last_t = np.zeros(4)
        obs_agv_t = np.zeros(4)
        v_agv = obs_agv_t - obs_agv_last_t
        obs_agv_now = np.concatenate((obs_agv_t, v_agv))
        done = False

        # ---------------- 核心计时区开始 ----------------
        start_time = time.perf_counter()
        for i in range(O_num):
            action_job, action_prob_job = Job_selection_rule_agent.select_action(obs_job_now)
            action_mac, action_prob_mac = Machine_selection_rule_agent.select_action(obs_mac_now)
            action_agv, action_prob_agv = AGV_selection_rule_agent.select_action(obs_agv_now)

            job_action.append(action_job)
            mac_action.append(action_mac)
            agv_action.append(action_agv)

            # 使用handle_rule函数来简化逻辑并增加健壮性
            job_i = handle_rule(action_job, job_rule_mapping)
            mac_i = handle_rule(action_mac, mac_rule_mapping, Job_i=job_i)
            agv_i = handle_rule(action_agv, agv_rule_mapping, Job_i=job_i, Machine=mac_i)
            Sit.scheduling(job_i, mac_i, agv_i)

            obs_m_t, obs_a_t, obs_j_t = Sit.features()
            v_job = obs_j_t - obs_job_t
            obs_job_next = np.concatenate((obs_j_t, v_job))
            v_mac = obs_m_t - obs_mac_t
            obs_mac_next = np.concatenate((obs_m_t, v_mac))
            v_agv = obs_a_t - obs_agv_t
            obs_agv_next = np.concatenate((obs_a_t, v_agv))

            obs_job_t = obs_j_t
            obs_mac_t = obs_m_t
            obs_agv_t = obs_a_t

            # 状态更新
            obs_job_now = obs_job_next
            obs_mac_now = obs_mac_next
            obs_agv_now = obs_agv_next

            if i == O_num - 1:
                done = True
            if done:
                break

        end_time = time.perf_counter()
        # ---------------- 核心计时区结束 ----------------

        # 计算单次工序的平均调度耗时 (转换为毫秒)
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

    # 返回增加第四个参数：平均决策时间(ms)
    return calculate_mean(value), min(value), calculate_standard_deviation(value), calculate_mean(step_times)


if __name__ == '__main__':
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=50, reload_filename='data/DDT_0.5/E_ave50/30_5_3.npy')
    mean, min_value, std, avg_time = Test(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                          Job_DDT, total_AGV, New_insert, E_ave)
    print(f'平均值: {mean:.2f}, 最小值: {min_value:.2f}, 标准差: {std:.2f}, 每步决策时间: {avg_time:.2f} ms')