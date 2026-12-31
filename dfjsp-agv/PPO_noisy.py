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
from gantt import draw_chart
from utils.instance_gen import instance_generator1
from color_noisy import generate_colored_noise

m_seed = 3407
# 设置seed
torch.manual_seed(m_seed)

device = torch.device('cuda') if torch.cuda.is_available() \
    else torch.device('cpu')


# print(device)


class Actor(nn.Module):
    def __init__(self, num_input, num_output, node_num=100):
        super(Actor, self).__init__()
        self.train_mode = True  # Default to training mode
        self.fc1 = nn.Linear(num_input, node_num)
        self.fc2 = nn.Linear(node_num, node_num)
        self.fc3 = nn.Linear(node_num, node_num)
        self.fc4 = nn.Linear(node_num, node_num)
        self.fc5 = nn.Linear(node_num, node_num)
        self.action_head = nn.Linear(node_num, num_output)

    def forward(self, x):
        x1 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x1))
        x3 = F.relu(self.fc3(x2))
        x4 = F.relu(x3 + x1)
        x5 = F.relu(x4 + x1)
        x6 = F.relu(self.fc4(x5))
        x7 = F.relu(self.fc5(x6))
        x8 = F.relu(x7 + x5)
        x9 = F.relu(x8 + x5)
        # PPO_noisy.py 中的噪声注入代码
        if self.train_mode:
            # 生成与神经元维度匹配的有色噪声
            colored_noise = generate_colored_noise(x9.shape[1], 0.5)
            # 将噪声叠加到网络信号上，增强探索
            x9 = x9 + torch.tensor(colored_noise, dtype=torch.float32).unsqueeze(0)
        action_prob = F.softmax(self.action_head(x9), dim=1)
        # # 裁剪
        #     x10 = self.action_head(x9)
        #     colored_noise = generate_colored_noise(x10.shape[1], 0.5)
        #     x10 = x10 + torch.tensor(colored_noise, dtype=torch.float32)
        #     perturbed_action_prob = torch.clamp(x10, 0, 1)
        #     perturbed_action_prob = perturbed_action_prob / perturbed_action_prob.sum(dim=1, keepdim=True)
        # action_prob = F.softmax(perturbed_action_prob, dim=1)
        return action_prob


class Critic(nn.Module):
    def __init__(self, num_input, num_output=1, node_num=100):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(num_input, node_num)
        self.fc2 = nn.Linear(node_num, node_num)
        self.fc3 = nn.Linear(node_num, node_num)
        self.fc4 = nn.Linear(node_num, node_num)
        self.fc5 = nn.Linear(node_num, node_num)
        self.state_value = nn.Linear(node_num, num_output)

    def forward(self, x):
        x1 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x1))
        x3 = F.relu(self.fc3(x2))
        x4 = F.relu(x3 + x1)
        x5 = F.relu(x4 + x1)
        x6 = F.relu(self.fc4(x5))
        x7 = F.relu(self.fc5(x6))
        x8 = F.relu(x7 + x5)
        x9 = F.relu(x8 + x5)
        value = self.state_value(x9)
        return value


class PPO:
    def __init__(self, n_states, n_actions, unit_num=100, memory_size=5, batch_size=32, clip_ep=0.2, O_num=20,
                 new_insert=10, e_ave=50, m_num=5, device=None):
        super(PPO, self).__init__()
        self.memory_size = memory_size
        self.batch_size = batch_size  # update batch size
        self.epsilon = clip_ep
        self.n_states = n_states
        self.n_actions = n_actions
        self.new_insert = new_insert
        self.e_ave = e_ave
        self.m_num = m_num
        self.device = device

        self.gamma = 0.999  # reward discount
        self.A_LR = 1e-3  # learning rate for actor
        self.C_LR = 3e-3  # learning rate for critic
        self.UPDATE_STEPS = 10  # update steps
        self.max_grad_norm = 0.5

        self.actor_net = Actor(self.n_states, self.n_actions, node_num=unit_num).to(device)
        self.critic_net = Critic(self.n_states, node_num=unit_num).to(device)

        self.actor_optimizer = optimizer.Adam(self.actor_net.parameters(), self.A_LR)
        self.critic_net_optimizer = optimizer.Adam(self.critic_net.parameters(), self.C_LR)

        # if not os.path.exists('param'):
        if not os.path.exists(
                'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num, self.new_insert)):
            os.makedirs(
                'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num, self.new_insert))

        self.capacity = self.memory_size * O_num

        self.priorities = np.zeros([self.capacity], dtype=np.float32)
        self.alpha = 0.6  # parameters for priority replay
        self.beta = 0.4
        self.upper_bound = 1
        self.convergence_episode = 2000
        self.beta_increment = (self.upper_bound - self.beta) / self.convergence_episode
        self.train_steps = 0
        self.PER_NUM = 1

    def select_action(self, state):
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_prob = self.actor_net(state)
        c = Categorical(action_prob)
        action = c.sample()
        # action = torch.argmax(action_prob, dim=1)
        return action.item(), action_prob[:, action.item()].item()

    def get_value_job(self, state):
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        with torch.no_grad():
            value = self.critic_net(state)
        return value.item()

    def save_params1(self):
        # torch.save(self.actor_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'Job_actor_net.model')
        # torch.save(self.critic_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'Job_critic_net.model')

        torch.save(self.actor_net.state_dict(), 'param/Job_actor_net.model')
        torch.save(self.critic_net.state_dict(), 'param/Job_critic_net.model')

    def save_params2(self):
        # torch.save(self.actor_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'Machine_actor_net.model')
        # torch.save(self.critic_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'Machine_critic_net.model')
        torch.save(self.actor_net.state_dict(), 'param/Machine_actor_net.model')
        torch.save(self.critic_net.state_dict(), 'param/Machine_critic_net.model')

    def save_params3(self):
        # torch.save(self.actor_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'AGV_actor_net.model')
        # torch.save(self.critic_net.state_dict(),
        #            'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                                      self.new_insert) + 'AGV_critic_net.model')
        torch.save(self.actor_net.state_dict(), 'param/AGV_actor_net.model')
        torch.save(self.critic_net.state_dict(), 'param/AGV_critic_net.model')

    def load_params1(self):
        # self.critic_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'Job_critic_net.model'))
        # self.actor_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'Job_actor_net.model'))
        self.critic_net.load_state_dict(torch.load('param/Job_critic_net.model'))
        self.actor_net.load_state_dict(torch.load('param/Job_actor_net.model'))

    def load_params2(self):
        # self.critic_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'Machine_critic_net.model'))
        # self.actor_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'Machine_actor_net.model'))
        self.critic_net.load_state_dict(torch.load('param/Machine_critic_net.model'))
        self.actor_net.load_state_dict(torch.load('param/Machine_actor_net.model'))

    def load_params3(self):
        # self.critic_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'AGV_critic_net.model'))
        # self.actor_net.load_state_dict(torch.load(
        #     'param/net_param/E_ave_{}/m_num_{}/new_insert_{}/'.format(self.e_ave, self.m_num,
        #                                                               self.new_insert) + 'AGV_actor_net.model'))
        self.critic_net.load_state_dict(torch.load('param/AGV_critic_net.model'))
        self.actor_net.load_state_dict(torch.load('param/AGV_actor_net.model'))

    def learn(self, state, action, d_r, old_prob, w=None):
        if w is not None:
            weights = torch.tensor(w, dtype=torch.float).view(-1, 1).to(self.device)
        else:
            weights = 1
        #  compute the advantage
        d_reward = d_r.view(-1, 1).to(self.device)
        V = self.critic_net(state)
        delta = d_reward - V
        advantage = delta.detach()

        # epoch iteration, PPO core!
        action_prob = self.actor_net(state).gather(1, action)  # new policy
        ratio = (action_prob / old_prob)
        surrogate = ratio * advantage
        clip_loss = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage
        action_loss = -torch.min(surrogate, clip_loss).mean()

        # update actor network
        self.actor_optimizer.zero_grad()
        action_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_net.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # update critic network
        value_loss = sum((d_reward - V).pow(2) / d_reward.size(0) * weights)
        self.critic_net_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_net.parameters(), self.max_grad_norm)
        self.critic_net_optimizer.step()
        # calculate priorities
        if self.train_steps > self.convergence_episode:
            for w in range(len(advantage)):
                if advantage[w] < 0:
                    advantage[w] = 1e-5
        prob = abs(advantage) ** self.alpha
        return np.array(prob).flatten()

    def update(self, bs, ba, br, bp):
        # get old actor log prob
        old_log_prob = torch.tensor(bp, dtype=torch.float).view(-1, 1).to(device)
        state = torch.tensor(np.array(bs), dtype=torch.float).to(device)
        action = torch.tensor(ba, dtype=torch.long).view(-1, 1).to(device)
        d_reward = torch.tensor(br, dtype=torch.float).to(device)

        for i in range(self.UPDATE_STEPS):
            self.train_steps += 1
            # # replay all experience
            for index in BatchSampler(SubsetRandomSampler(range(len(ba))), self.batch_size, False):
                self.priorities[index] = self.learn(state[index], action[index], d_reward[index], old_log_prob[index])
                # priority replay
            for w in range(self.PER_NUM):
                prob1 = self.priorities / np.sum(self.priorities)
                indices = np.random.choice(len(prob1), self.batch_size, p=prob1)
                weights = (len(ba) * prob1[indices]) ** (- self.beta)
                if self.beta < self.upper_bound:
                    self.beta += self.beta_increment
                weights = weights / np.max(weights)
                weights = np.array(weights, dtype=np.float32)
                self.learn(state[indices], action[indices], d_reward[indices], old_log_prob[indices], weights)


def handle_rule(rule_value, rule_functions, Job_i=None, Machine=None):
    """
    根据给定的规则值从规则函数映射中选择并执行相应的函数。
    支持函数接受不同参数组合的情况，包括Job_i和Param2。
    """
    try:
        func = rule_functions[rule_value]
        params = signature(func).parameters

        # 准备参数字典，只包含函数实际需要的参数
        args_to_pass = {name: value for name, value in {'Job_i': Job_i, 'Machine': Machine}.items() if name in params}

        # 检查是否有预期的参数没有提供
        missing_required_args = [name for name in params if
                                 name not in args_to_pass and params[name].default == params[name].empty]
        if missing_required_args:
            print(
                f"Warning: Function {func.__name__} requires the following arguments which were not provided: {', '.join(missing_required_args)}.")
            return None

        # 调用函数并传入准备好的参数
        return func(**args_to_pass)

    except IndexError:
        print(f"Warning: Rule value {rule_value} is out of bounds.")
        return None
    except TypeError as e:
        print(f"TypeError: {e}")
        return None


def main(is_reschedule=False):
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200,
        reload_filename='data/E_ave50/30_10_5.npy')  # 每次训练要改参数,M_num,New_insert,E_ave
    # Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator1(
    #     Total_AGV=2, New_insert=2, E_ave=50)  # 每次训练要改参数,M_num,New_insert,E_ave
    #初始化了三个 PPO 智能体
    Job_selection_rule_agent = PPO(n_states=8, n_actions=4, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                   O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)
    Machine_selection_rule_agent = PPO(n_states=8, n_actions=5, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                       O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)
    AGV_selection_rule_agent = PPO(n_states=8, n_actions=5, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                                   O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)

    if is_reschedule:
        Job_selection_rule_agent.load_params1()
        Machine_selection_rule_agent.load_params2()
        AGV_selection_rule_agent.load_params3()
        print("加载成功")
    column = ["episode", "mean_tard", "reward", "min_mean_tard"]
    results = pd.DataFrame(columns=column, dtype=float)

    index = 0
    converged = 0
    min_make_span = 100000
    min_tard = 100000
    converged_value = []

    t0 = time.time()
    for i_epoch in range(9000):
        if time.time() - t0 >= 7200:
            # if time.time() - t0 >= 10:
            # if time.time() - t0 >= 36000:
            # if time.time() - t0 >= 10800:
            break
        bs_job, ba_job, br_job, bp_job = [], [], [], []
        bs_mac, ba_mac, br_mac, bp_mac = [], [], [], []
        bs_agv, ba_agv, br_agv, bp_agv = [], [], [], []
        for m in range(Job_selection_rule_agent.memory_size):  # memory size is the number of complete episode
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
            buffer_s_job, buffer_a_job, buffer_r_job, buffer_p_job = [], [], [], []
            buffer_s_mac, buffer_a_mac, buffer_r_mac, buffer_p_mac = [], [], [], []
            buffer_s_agv, buffer_a_agv, buffer_r_agv, buffer_p_agv = [], [], [], []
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
            episode_reward = 0
            done = False
            for i in range(O_num):
                action_job, action_prob_job = Job_selection_rule_agent.select_action(obs_job_now)
                action_mac, action_prob_mac = Machine_selection_rule_agent.select_action(obs_mac_now)
                action_agv, action_prob_agv = AGV_selection_rule_agent.select_action(obs_agv_now)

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

                r_t = Sit.reward()

                buffer_s_job.append(obs_job_now)
                buffer_a_job.append(action_job)
                buffer_r_job.append(r_t)
                buffer_p_job.append(action_prob_job)

                buffer_s_mac.append(obs_mac_now)
                buffer_a_mac.append(action_mac)
                buffer_r_mac.append(r_t)
                buffer_p_mac.append(action_prob_mac)

                buffer_s_agv.append(obs_agv_now)
                buffer_a_agv.append(action_agv)
                buffer_r_agv.append(r_t)
                buffer_p_agv.append(action_prob_agv)

                # 状态更新
                obs_job_now = obs_job_next
                obs_mac_now = obs_mac_next
                obs_agv_now = obs_agv_next

                episode_reward += r_t

                if i == O_num - 1:
                    done = True
                if done:
                    v_s_ = 0
                    discounted_r_job = []
                    for r in buffer_r_job[::-1]:
                        v_s_ = r + Job_selection_rule_agent.gamma * v_s_
                        discounted_r_job.append(v_s_)
                    discounted_r_job.reverse()

                    bs_job[len(bs_job):len(bs_job)] = buffer_s_job
                    ba_job[len(ba_job):len(ba_job)] = buffer_a_job
                    br_job[len(br_job):len(br_job)] = discounted_r_job
                    bp_job[len(bp_job):len(bp_job)] = buffer_p_job

                    bs_mac[len(bs_mac):len(bs_mac)] = buffer_s_mac
                    ba_mac[len(ba_mac):len(ba_mac)] = buffer_a_mac
                    br_mac[len(br_mac):len(br_mac)] = discounted_r_job
                    bp_mac[len(bp_mac):len(bp_mac)] = buffer_p_mac

                    bs_agv[len(bs_agv):len(bs_agv)] = buffer_s_agv
                    ba_agv[len(ba_agv):len(ba_agv)] = buffer_a_agv
                    br_agv[len(br_agv):len(br_agv)] = discounted_r_job
                    bp_agv[len(bp_agv):len(bp_agv)] = buffer_p_agv

                    index = i_epoch * Job_selection_rule_agent.memory_size + m
                    total_tadiness = 0
                    Job = Sit.Jobs
                    End = []
                    for Ji in range(len(Job)):
                        End.append(max(Job[Ji].End))
                        if max(Job[Ji].End) > D[Ji]:
                            total_tadiness += (abs(max(Job[Ji].End) - D[Ji]))
                    mean_total_tardiness = total_tadiness / J_num

                    # if min_make_span > mean_total_tardiness:
                    #     min_make_span = mean_total_tardiness

                    if min_tard >= mean_total_tardiness:
                        min_tard = mean_total_tardiness

                    print('{}    {}    {:.2f}  {}'.format(i_epoch, mean_total_tardiness, episode_reward, min_tard))

                    results.loc[index] = [i_epoch, mean_total_tardiness, episode_reward, min_tard]
                    converged_value.append(mean_total_tardiness)
                    if len(converged_value) >= 31:
                        converged_value.pop(0)
                    break
        Job_selection_rule_agent.update(bs_job, ba_job, br_job, bp_job)
        Machine_selection_rule_agent.update(bs_mac, ba_mac, br_mac, bp_mac)
        AGV_selection_rule_agent.update(bs_agv, ba_agv, br_agv, bp_agv)
        converged = index
        if min(converged_value) == max(converged_value) and len(converged_value) >= 30:
            converged = index
            break
    if not os.path.exists('results/E_ave_{}/m_num_{}/new_insert_{}/'.format(E_ave, M_num, New_insert)):
        os.makedirs('results/E_ave_{}/m_num_{}/new_insert_{}/'.format(E_ave, M_num, New_insert))
    results.to_csv("results/E_ave_{}/m_num_{}/new_insert_{}/".format(E_ave, M_num, New_insert) + "train_result1.csv")
    if not is_reschedule:
        Job_selection_rule_agent.save_params1()
        Machine_selection_rule_agent.save_params2()
        AGV_selection_rule_agent.save_params3()

    # return min(converged_value), converged, time.time() - t0, min_make_span


if __name__ == '__main__':
    main(is_reschedule=False)
