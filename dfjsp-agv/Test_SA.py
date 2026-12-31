import os
import time
import numpy as np
import torch
from Job_shop import Situation
from PPO_SA import SA_PPO, handle_rule


def Test_SA(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert,
            E_ave):
    agent = SA_PPO(n_states=24, n_actions=100)
    model_path = 'param_SA/actor_net.model'
    if os.path.exists(model_path):
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        agent.actor_net.load_state_dict(torch.load(model_path, map_location=device))
        agent.actor_net.eval()

    Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
    job_rule_mapping = {0: Sit.job_rule1, 1: Sit.job_rule2, 2: Sit.job_rule3, 3: Sit.job_rule4}
    mac_rule_mapping = {0: Sit.machine_rule1, 1: Sit.machine_rule2, 2: Sit.machine_rule3, 3: Sit.machine_rule4,
                        4: Sit.machine_rule5}
    agv_rule_mapping = {0: Sit.agv_rule1, 1: Sit.agv_rule2, 2: Sit.agv_rule3, 3: Sit.agv_rule4, 4: Sit.agv_rule5}

    obs_j, obs_m, obs_a = np.zeros(8), np.zeros(8), np.zeros(8)
    done = False

    # --- 核心计时开始 ---
    start_time = time.perf_counter()
    for i in range(O_num):
        obs_combined = np.concatenate((obs_j, obs_m, obs_a))
        action_id, _ = agent.select_action(obs_combined)

        job_idx = action_id // 25
        mac_idx = (action_id % 25) // 5
        agv_idx = action_id % 5

        job_i = handle_rule(job_idx, job_rule_mapping)
        mac_i = handle_rule(mac_idx, mac_rule_mapping, Job_i=job_i)
        agv_i = handle_rule(agv_idx, agv_rule_mapping, Job_i=job_i, Machine=mac_i)
        Sit.scheduling(job_i, mac_i, agv_i)

        obs_m_t, obs_a_t, obs_j_t = Sit.features()
        obs_j = np.concatenate((obs_j_t, obs_j_t - obs_j[:4]))
        obs_m = np.concatenate((obs_m_t, obs_m_t - obs_m[:4]))
        obs_a = np.concatenate((obs_a_t, obs_a_t - obs_a[:4]))

        if i == O_num - 1: done = True
        if done: break

    end_time = time.perf_counter()
    # --- 核心计时结束 ---

    avg_step_time_ms = ((end_time - start_time) / O_num) * 1000

    total_tardiness = sum([max(0, max(Job_obj.End) - D[idx]) for idx, Job_obj in enumerate(Sit.Jobs)])
    mean_val = total_tardiness / J_num

    # 凑足 4 个返回值，单次推演缺省 min/std 填充 0.0
    return mean_val, mean_val, 0.0, avg_step_time_ms