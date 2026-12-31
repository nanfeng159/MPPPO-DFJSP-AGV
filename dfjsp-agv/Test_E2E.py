import os
import time
import numpy as np
import torch
from Job_shop import Situation
from MAPPO_E2E import MaskedPPO


def load_e2e_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MAX_J, MAX_M, MAX_AGV = 30, 10, 5

    Job_agent = MaskedPPO(n_states=8, n_actions=MAX_J, memory_size=9, O_num=100)
    Machine_agent = MaskedPPO(n_states=8, n_actions=MAX_M, memory_size=9, O_num=100)
    AGV_agent = MaskedPPO(n_states=8, n_actions=MAX_AGV, memory_size=9, O_num=100)

    model_dir = 'param_E2E'
    try:
        Job_agent.actor_net.load_state_dict(torch.load(f'{model_dir}/Job_actor_net.model', map_location=device))
        Machine_agent.actor_net.load_state_dict(torch.load(f'{model_dir}/Machine_actor_net.model', map_location=device))
        AGV_agent.actor_net.load_state_dict(torch.load(f'{model_dir}/AGV_actor_net.model', map_location=device))

        Job_agent.actor_net.eval()
        Machine_agent.actor_net.eval()
        AGV_agent.actor_net.eval()
        return Job_agent, Machine_agent, AGV_agent, device
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None, None, device


def Test_E2E(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV,
             New_insert, E_ave, Job_agent=None, Machine_agent=None, AGV_agent=None):
    if Job_agent is None or Machine_agent is None or AGV_agent is None:
        Job_agent, Machine_agent, AGV_agent, _ = load_e2e_models()

    MAX_J, MAX_M, MAX_AGV = 30, 10, 5
    Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)

    obs_j_now = np.concatenate((np.zeros(4), np.zeros(4)))
    obs_m_now = np.concatenate((np.zeros(4), np.zeros(4)))
    obs_a_now = np.concatenate((np.zeros(4), np.zeros(4)))

    # --- 核心计时开始 ---
    start_time = time.perf_counter()
    for i in range(O_num):
        eligible_jobs = [j for j in range(J_num) if Sit.OP[j] < Sit.J[j]]
        if not eligible_jobs:
            break

        eligible_jobs = sorted(eligible_jobs, key=lambda j: (D[j] - i) * Job_DDT[j])
        window_size = min(len(eligible_jobs), MAX_J)
        window_jobs = eligible_jobs[:window_size]

        job_mask = np.zeros(MAX_J, dtype=np.float32)
        job_mask[:window_size] = 1.0

        action_window, _ = Job_agent.select_action(obs_j_now, job_mask)
        if action_window >= window_size:
            action_window = 0
        action_job = window_jobs[action_window]

        On_current = Sit.OP[action_job]
        valid_machines = [m for m in range(M_num) if Processing_time[action_job][On_current][m] != -1]

        mac_mask = np.zeros(MAX_M, dtype=np.float32)
        mac_size = min(len(valid_machines), MAX_M)

        if mac_size == 0:
            mac_mask[0] = 1.0
            valid_machines = [0]
            mac_size = 1
        else:
            mac_mask[:mac_size] = 1.0

        action_mac_window, _ = Machine_agent.select_action(obs_m_now, mac_mask)
        if action_mac_window >= mac_size:
            action_mac_window = 0
        action_mac = valid_machines[action_mac_window]

        agv_mask = np.zeros(MAX_AGV, dtype=np.float32)
        actual_valid_agv = min(total_AGV, MAX_AGV)

        if actual_valid_agv == 0:
            agv_mask[0] = 1.0
            actual_valid_agv = 1
        else:
            agv_mask[:actual_valid_agv] = 1.0

        action_agv, _ = AGV_agent.select_action(obs_a_now, agv_mask)
        if action_agv >= actual_valid_agv:
            action_agv = 0

        Sit.scheduling(action_job, action_mac, action_agv)

        next_m, next_a, next_j = Sit.features()
        obs_j_now = np.concatenate((next_j, next_j - obs_j_now[:4]))
        obs_m_now = np.concatenate((next_m, next_m - obs_m_now[:4]))
        obs_a_now = np.concatenate((next_a, next_a - obs_a_now[:4]))

    end_time = time.perf_counter()
    # --- 核心计时结束 ---

    avg_step_time_ms = ((end_time - start_time) / O_num) * 1000

    total_tardiness = sum(max(0, max(Job_obj.End) - D[idx]) for idx, Job_obj in enumerate(Sit.Jobs))
    mean_val = total_tardiness / J_num

    # 凑足 4 个返回值，单次推演缺省 min/std 填充 0.0
    return mean_val, mean_val, 0.0, avg_step_time_ms