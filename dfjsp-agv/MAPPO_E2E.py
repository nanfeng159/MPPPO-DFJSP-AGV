import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optimizer
from torch.distributions import Categorical
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from Instance_Generator import instance_generator
from Job_shop import Situation

# 基础配置
m_seed = 3407
torch.manual_seed(m_seed)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class MaskedActor(nn.Module):
    def __init__(self, num_input, num_output, node_num=100):
        super(MaskedActor, self).__init__()
        self.fc1 = nn.Linear(num_input, node_num)
        self.fc2 = nn.Linear(node_num, node_num)
        self.action_head = nn.Linear(node_num, num_output)

    def forward(self, x, mask=None):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.action_head(x)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e8)
        action_prob = F.softmax(logits, dim=-1)
        return action_prob


class Critic(nn.Module):
    def __init__(self, num_input, node_num=100):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(num_input, node_num)
        self.fc2 = nn.Linear(node_num, node_num)
        self.state_value = nn.Linear(node_num, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.state_value(x)


class MaskedPPO:
    def __init__(self, n_states, n_actions, unit_num=100, memory_size=9, batch_size=32, clip_ep=0.2, O_num=20):
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.epsilon = clip_ep
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = 0.999
        self.UPDATE_STEPS = 10
        self.max_grad_norm = 0.5

        self.actor_net = MaskedActor(self.n_states, self.n_actions, node_num=unit_num).to(device)
        self.critic_net = Critic(self.n_states, node_num=unit_num).to(device)

        self.actor_optimizer = optimizer.Adam(self.actor_net.parameters(), 1e-3)
        self.critic_net_optimizer = optimizer.Adam(self.critic_net.parameters(), 3e-3)

        self.capacity = self.memory_size * O_num
        self.priorities = np.zeros([self.capacity], dtype=np.float32)
        self.alpha = 0.6
        self.beta = 0.4
        self.upper_bound = 1
        self.convergence_episode = 2000
        self.beta_increment = (self.upper_bound - self.beta) / self.convergence_episode
        self.train_steps = 0

    def select_action(self, state, mask):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).to(device)
        with torch.no_grad():
            action_prob = self.actor_net(state, mask_tensor)
        c = Categorical(action_prob)
        action = c.sample()
        return action.item(), action_prob[0, action.item()].item()

    def learn(self, state, action, d_r, old_prob, mask, w=None):
        weights = torch.tensor(w, dtype=torch.float).view(-1, 1).to(device) if w is not None else 1
        d_reward = d_r.view(-1, 1).to(device)
        V = self.critic_net(state)
        advantage = (d_reward - V).detach()

        action_prob = self.actor_net(state, mask).gather(1, action)
        ratio = action_prob / old_prob
        surrogate = ratio * advantage
        clip_loss = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage
        action_loss = -torch.min(surrogate, clip_loss).mean()

        self.actor_optimizer.zero_grad()
        action_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_net.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        value_loss = sum((d_reward - V).pow(2) / d_reward.size(0) * weights)
        self.critic_net_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_net.parameters(), self.max_grad_norm)
        self.critic_net_optimizer.step()

        return np.array(abs(advantage).cpu()).flatten() ** self.alpha

    def update(self, bs, ba, br, bp, bm):
        old_log_prob = torch.tensor(bp, dtype=torch.float).view(-1, 1).to(device)
        state = torch.tensor(np.array(bs), dtype=torch.float).to(device)
        action = torch.tensor(ba, dtype=torch.long).view(-1, 1).to(device)
        d_reward = torch.tensor(br, dtype=torch.float).to(device)
        masks = torch.tensor(np.array(bm), dtype=torch.float).to(device)

        for _ in range(self.UPDATE_STEPS):
            self.train_steps += 1
            for index in BatchSampler(SubsetRandomSampler(range(len(ba))), self.batch_size, False):
                self.priorities[index] = self.learn(state[index], action[index], d_reward[index], old_log_prob[index],
                                                    masks[index])

            prob1 = self.priorities / np.sum(self.priorities)
            indices = np.random.choice(len(prob1), self.batch_size, p=prob1)
            weights = (len(ba) * prob1[indices]) ** (-self.beta)
            if self.beta < self.upper_bound:
                self.beta += self.beta_increment
            weights = weights / np.max(weights)
            self.learn(state[indices], action[indices], d_reward[indices], old_log_prob[indices], masks[indices],
                       np.array(weights, dtype=np.float32))


def main():
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200, reload_filename='data/E_ave50/30_10_5.npy')

    # 实例化三个基于实体ID选择的端到端智能体
    Job_agent = MaskedPPO(n_states=8, n_actions=J_num, memory_size=9, O_num=O_num)
    Machine_agent = MaskedPPO(n_states=8, n_actions=M_num, memory_size=9, O_num=O_num)
    AGV_agent = MaskedPPO(n_states=8, n_actions=total_AGV, memory_size=9, O_num=O_num)

    column = ["episode", "mean_tard", "reward", "min_mean_tard"]
    results = pd.DataFrame(columns=column, dtype=float)
    min_tard = 100000
    t0 = time.time()

    for i_epoch in range(2000):  # 设置为2000轮收敛对照
        if time.time() - t0 >= 10800: break

        bs_j, ba_j, br_j, bp_j, bm_j = [], [], [], [], []
        bs_m, ba_m, br_m, bp_m, bm_m = [], [], [], [], []
        bs_a, ba_a, br_a, bp_a, bm_a = [], [], [], [], []

        for m in range(Job_agent.memory_size):
            Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)

            buffer_s_j, buffer_a_j, buffer_r_j, buffer_p_j, buffer_m_j = [], [], [], [], []
            buffer_s_m, buffer_a_m, buffer_r_m, buffer_p_m, buffer_m_m = [], [], [], [], []
            buffer_s_a, buffer_a_a, buffer_r_a, buffer_p_a, buffer_m_a = [], [], [], [], []

            obs_j_t, obs_m_t, obs_a_t = np.zeros(4), np.zeros(4), np.zeros(4)
            obs_j_now = np.concatenate((obs_j_t, np.zeros(4)))
            obs_m_now = np.concatenate((obs_m_t, np.zeros(4)))
            obs_a_now = np.concatenate((obs_a_t, np.zeros(4)))

            episode_reward = 0

            for i in range(O_num):
                # 1. 生成 Job Mask (只有未完工的工件可选)
                job_mask = np.zeros(J_num, dtype=np.float32)
                for j_idx in range(J_num):
                    if Sit.OP[j_idx] < Sit.J[j_idx]:
                        job_mask[j_idx] = 1.0
                if job_mask.sum() == 0:
                    break
                # 采样工件
                action_job, prob_job = Job_agent.select_action(obs_j_now, job_mask)

                # 2. 生成 Machine Mask (根据选定工件的当前工序，过滤可用机器)
                mac_mask = np.zeros(M_num, dtype=np.float32)
                On_current = Sit.OP[action_job]
                for m_idx in range(M_num):
                    if Processing_time[action_job][On_current][m_idx] != -1:
                        mac_mask[m_idx] = 1.0

                # 采样机器
                action_mac, prob_mac = Machine_agent.select_action(obs_m_now, mac_mask)

                # 3. 生成 AGV Mask (所有实体车辆均可用)
                agv_mask = np.ones(total_AGV, dtype=np.float32)
                action_agv, prob_agv = AGV_agent.select_action(obs_a_now, agv_mask)

                # 环境步进推演（不再依赖规则库，直接传递物理实体ID）
                Sit.scheduling(action_job, action_mac, action_agv)

                # 状态与特征提取
                next_m, next_a, next_j = Sit.features()
                obs_j_next = np.concatenate((next_j, next_j - obs_j_now[:4]))
                obs_m_next = np.concatenate((next_m, next_m - obs_m_now[:4]))
                obs_a_next = np.concatenate((next_a, next_a - obs_a_now[:4]))

                r_t = Sit.reward()

                # 历史经验收集（加入 Mask 向量存储）
                buffer_s_j.append(obs_j_now);
                buffer_a_j.append(action_job);
                buffer_r_j.append(r_t);
                buffer_p_j.append(prob_job);
                buffer_m_j.append(job_mask)
                buffer_s_m.append(obs_m_now);
                buffer_a_m.append(action_mac);
                buffer_r_m.append(r_t);
                buffer_p_m.append(prob_mac);
                buffer_m_m.append(mac_mask)
                buffer_s_a.append(obs_a_now);
                buffer_a_a.append(action_agv);
                buffer_r_a.append(r_t);
                buffer_p_a.append(prob_agv);
                buffer_m_a.append(agv_mask)

                obs_j_now, obs_m_now, obs_a_now = obs_j_next, obs_m_next, obs_a_next
                episode_reward += r_t

            # 奖励打折与合并到主批次
            v_s_j, v_s_m, v_s_a = 0, 0, 0
            dr_j, dr_m, dr_a = [], [], []
            for r in buffer_r_j[::-1]: v_s_j = r + Job_agent.gamma * v_s_j; dr_j.append(v_s_j)
            for r in buffer_r_m[::-1]: v_s_m = r + Machine_agent.gamma * v_s_m; dr_m.append(v_s_m)
            for r in buffer_r_a[::-1]: v_s_a = r + AGV_agent.gamma * v_s_a; dr_a.append(v_s_a)
            dr_j.reverse();
            dr_m.reverse();
            dr_a.reverse()

            bs_j.extend(buffer_s_j);
            ba_j.extend(buffer_a_j);
            br_j.extend(dr_j);
            bp_j.extend(buffer_p_j);
            bm_j.extend(buffer_m_j)
            bs_m.extend(buffer_s_m);
            ba_m.extend(buffer_a_m);
            br_m.extend(dr_m);
            bp_m.extend(buffer_p_m);
            bm_m.extend(buffer_m_m)
            bs_a.extend(buffer_s_a);
            ba_a.extend(buffer_a_a);
            br_a.extend(dr_a);
            bp_a.extend(buffer_p_a);
            bm_a.extend(buffer_m_a)

            # 统计计算总拖期
            total_tardiness = sum([max(0, max(Job_obj.End) - D[idx]) for idx, Job_obj in enumerate(Sit.Jobs)])
            mean_total_tardiness = total_tardiness / J_num
            if min_tard >= mean_total_tardiness: min_tard = mean_total_tardiness

            index = i_epoch * Job_agent.memory_size + m
            results.loc[index] = [i_epoch, mean_total_tardiness, episode_reward, min_tard]
            print(f'Epoch {i_epoch} | E2E-MAPPO Mean Tardiness: {mean_total_tardiness:.2f} | Min: {min_tard:.2f}')

        # 网络参数批量更新
        Job_agent.update(bs_j, ba_j, br_j, bp_j, bm_j)
        Machine_agent.update(bs_m, ba_m, br_m, bp_m, bm_m)
        AGV_agent.update(bs_a, ba_a, br_a, bp_a, bm_a)

    save_dir = 'results_E2E_MAPPO/E_ave_200/m_num_10/new_insert_20/'
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    results.to_csv(save_dir + "train_result1.csv")

    if not os.path.exists('param_E2E'): os.makedirs('param_E2E')
    torch.save(Job_agent.actor_net.state_dict(), 'param_E2E/Job_actor_net.model')
    torch.save(Machine_agent.actor_net.state_dict(), 'param_E2E/Machine_actor_net.model')
    torch.save(AGV_agent.actor_net.state_dict(), 'param_E2E/AGV_actor_net.model')
    print("E2E-MAPPO 三智能体模型参数保存成功！")

if __name__ == '__main__':
    main()