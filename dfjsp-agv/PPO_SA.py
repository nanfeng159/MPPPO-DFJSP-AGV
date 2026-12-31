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
from inspect import signature

m_seed = 3407
torch.manual_seed(m_seed)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class Actor(nn.Module):
    def __init__(self, num_input, num_output=100, node_num=100):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(num_input, node_num)
        self.fc2 = nn.Linear(node_num, node_num)
        self.action_head = nn.Linear(node_num, num_output)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.action_head(x), dim=1)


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


class SA_PPO:
    def __init__(self, n_states, n_actions=100, unit_num=100, memory_size=9, batch_size=32, clip_ep=0.2, O_num=20):
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.epsilon = clip_ep
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = 0.999
        self.UPDATE_STEPS = 10
        self.max_grad_norm = 0.5

        self.actor_net = Actor(self.n_states, self.n_actions, node_num=unit_num).to(device)
        self.critic_net = Critic(self.n_states, node_num=unit_num).to(device)
        self.actor_optimizer = optimizer.Adam(self.actor_net.parameters(), 1e-3)
        self.critic_net_optimizer = optimizer.Adam(self.critic_net.parameters(), 3e-3)

        self.capacity = self.memory_size * O_num
        self.priorities = np.zeros([self.capacity], dtype=np.float32)
        self.alpha, self.beta = 0.6, 0.4
        self.beta_increment = (1.0 - self.beta) / 2000
        self.train_steps = 0

    def select_action(self, state):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        with torch.no_grad():
            action_prob = self.actor_net(state)
        c = Categorical(action_prob)
        action = c.sample()
        return action.item(), action_prob[:, action.item()].item()

    def learn(self, state, action, d_r, old_prob, w=None):
        weights = torch.tensor(w, dtype=torch.float).view(-1, 1).to(device) if w is not None else 1
        d_reward = d_r.view(-1, 1).to(device)
        V = self.critic_net(state)
        advantage = (d_reward - V).detach()

        action_prob = self.actor_net(state).gather(1, action)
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

    def update(self, bs, ba, br, bp):
        old_log_prob = torch.tensor(bp, dtype=torch.float).view(-1, 1).to(device)
        state = torch.tensor(np.array(bs), dtype=torch.float).to(device)
        action = torch.tensor(ba, dtype=torch.long).view(-1, 1).to(device)
        d_reward = torch.tensor(br, dtype=torch.float).to(device)

        for _ in range(self.UPDATE_STEPS):
            self.train_steps += 1
            for index in BatchSampler(SubsetRandomSampler(range(len(ba))), self.batch_size, False):
                self.priorities[index] = self.learn(state[index], action[index], d_reward[index], old_log_prob[index])

            prob1 = self.priorities / np.sum(self.priorities)
            indices = np.random.choice(len(prob1), self.batch_size, p=prob1)
            weights = (len(ba) * prob1[indices]) ** (-self.beta)
            if self.beta < 1.0: self.beta += self.beta_increment
            weights = weights / np.max(weights)
            self.learn(state[indices], action[indices], d_reward[indices], old_log_prob[indices],
                       np.array(weights, dtype=np.float32))


def handle_rule(rule_value, rule_functions, Job_i=None, Machine=None):
    try:
        func = rule_functions[rule_value]
        params = signature(func).parameters
        args_to_pass = {name: value for name, value in {'Job_i': Job_i, 'Machine': Machine}.items() if name in params}
        return func(**args_to_pass)
    except:
        return None


def main():
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200, reload_filename='data/E_ave50/30_10_5.npy')

    # 状态拼接：8(Job) + 8(Machine) + 8(AGV) = 24维状态输入；100维组合动作输出
    agent = SA_PPO(n_states=24, n_actions=100, memory_size=9, O_num=O_num)
    results = pd.DataFrame(columns=["episode", "mean_tard", "reward", "min_mean_tard"])
    min_tard = 100000
    t0 = time.time()

    for i_epoch in range(2000):  # 建议设置到2000轮，便于对齐与观察
        if time.time() - t0 >= 10800: break
        bs, ba, br, bp = [], [], [], []

        for m in range(agent.memory_size):
            Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV)
            job_rule_mapping = {0: Sit.job_rule1, 1: Sit.job_rule2, 2: Sit.job_rule3, 3: Sit.job_rule4}
            mac_rule_mapping = {0: Sit.machine_rule1, 1: Sit.machine_rule2, 2: Sit.machine_rule3, 3: Sit.machine_rule4,
                                4: Sit.machine_rule5}
            agv_rule_mapping = {0: Sit.agv_rule1, 1: Sit.agv_rule2, 2: Sit.agv_rule3, 3: Sit.agv_rule4,
                                4: Sit.agv_rule5}

            buffer_s, buffer_a, buffer_r, buffer_p = [], [], [], []
            obs_j, obs_m, obs_a = np.zeros(8), np.zeros(8), np.zeros(8)
            episode_reward = 0

            for i in range(O_num):
                # 拼接状态
                obs_combined = np.concatenate((obs_j, obs_m, obs_a))
                action_id, action_prob = agent.select_action(obs_combined)

                # 动作解耦解码 (4 * 5 * 5 = 100)
                job_idx = action_id // 25
                mac_idx = (action_id % 25) // 5
                agv_idx = action_id % 5

                job_i = handle_rule(job_idx, job_rule_mapping)
                mac_i = handle_rule(mac_idx, mac_rule_mapping, Job_i=job_i)
                agv_i = handle_rule(agv_idx, agv_rule_mapping, Job_i=job_i, Machine=mac_i)

                Sit.scheduling(job_i, mac_i, agv_i)
                obs_m_t, obs_a_t, obs_j_t = Sit.features()

                # 更新拼接特征
                obs_j = np.concatenate((obs_j_t, obs_j_t - obs_j[:4]))
                obs_m = np.concatenate((obs_m_t, obs_m_t - obs_m[:4]))
                obs_a = np.concatenate((obs_a_t, obs_a_t - obs_a[:4]))

                r_t = Sit.reward()
                buffer_s.append(obs_combined)
                buffer_a.append(action_id)
                buffer_r.append(r_t)
                buffer_p.append(action_prob)
                episode_reward += r_t

            v_s_ = 0
            discounted_r = []
            for r in buffer_r[::-1]:
                v_s_ = r + agent.gamma * v_s_
                discounted_r.append(v_s_)
            discounted_r.reverse()

            bs.extend(buffer_s)
            ba.extend(buffer_a)
            br.extend(discounted_r)
            bp.extend(buffer_p)

            total_tardiness = sum([max(0, max(Job_i.End) - D[idx]) for idx, Job_i in enumerate(Sit.Jobs)])
            mean_total_tardiness = total_tardiness / J_num
            if min_tard >= mean_total_tardiness: min_tard = mean_total_tardiness

            index = i_epoch * agent.memory_size + m
            results.loc[index] = [i_epoch, mean_total_tardiness, episode_reward, min_tard]
            print(f'{i_epoch} | SA-PPO Tard: {mean_total_tardiness:.2f} | Min: {min_tard:.2f}')

        agent.update(bs, ba, br, bp)

    save_dir = 'results_SA_PPO/E_ave_200/m_num_10/new_insert_20/'
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    results.to_csv(save_dir + "train_result1.csv")

    if not os.path.exists('param_SA'): os.makedirs('param_SA')
    torch.save(agent.actor_net.state_dict(), 'param_SA/actor_net.model')
    print("SA-PPO 模型参数保存成功！")

if __name__ == '__main__':
    main()