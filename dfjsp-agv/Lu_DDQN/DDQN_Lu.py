import copy

import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from lu_Job_shop import Situation
import numpy as np
from Instance_Generator import instance_generator


class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(DQN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, output_size)
        )
        # initialization of networks
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform(m.weight) #使用Xavier均匀初始化方法对模型m的权重进行初始化

    def forward(self, x):
        return self.layers(x)

class DDQN:
    def __init__(self, O_num):
        self.hidden_size = 30
        self.model = DQN(8, self.hidden_size, 9)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.target_model = copy.deepcopy(self.model)

        self.loss_fn = nn.MSELoss()


        # ------------Q-network Parameters-------------
        self.act_dim = [1, 2, 3, 4, 5, 6, 7, 8, 9]             #神经网络的输出节点
        self.obs_n = [0, 0, 0, 0, 0, 0, 0, 0]            #神经网络的输出节点
        self.gamma = 0.95
        self.global_step = 0
        self.update_target_steps = 200                # 更新目标函数的步长200
        self.tau = 0.01                               # 软更新参数

        self.epsilon = 1
        # self.epsilon_decrement = 1 / pow(O_num, 1.6)
        self.epsilon_decrement = 0.0012375

        self.L = 1500                                #Number of training episodes L

        self.buffer = deque(maxlen=2000)
        self.batch_size = 64


    def replace_target(self, tau):
        self.target_model.load_state_dict(self.model.state_dict())                                             #硬更新

    def replay(self):
        if self.global_step % self.update_target_steps == 0:
            self.replace_target(self.tau)

        minibatch = random.sample(self.buffer, self.batch_size)
        state_batch = np.array([x[0] for x in minibatch])
        action_batch = np.array([x[1] for x in minibatch])
        # 计算TD目标值
        y_batch = []
        for state, action, reward, next_state, done in minibatch:
            if done:
                y_batch.append(reward)
            else:
                next_state = torch.from_numpy(next_state).unsqueeze(0).to(torch.float32)
                # 用当前Q-网络计算下一状态的动作值,并求最大动作值对应的动作
                value = self.model(next_state)
                # 求最大动作值对应的动作
                action_max = torch.argmax(value).item()
                action_max_onehot = torch.eye(len(self.act_dim))[action_max]
                # 用目标Q-网络计算动作值
                value_next = self.target_model(next_state).squeeze(0)
                # 贪婪动作的动作值
                value_next_max = torch.dot(value_next, action_max_onehot)
                # TD目标值
                TD_target = reward + self.gamma * value_next_max
                y_batch.append(TD_target.item())
        y_batch = np.array(y_batch)
        # 将numpy.array数据转换为torch.tensor数据
        state_batch = torch.from_numpy(state_batch).to(torch.float32)
        action_batch = torch.from_numpy(action_batch).to(torch.float32)
        y_batch = torch.from_numpy(y_batch).to(torch.float32)

        # 声明训练过程
        self.model.train()

        # 预测批量值和损失函数
        pred = torch.sum(torch.multiply(self.model(state_batch), action_batch), dim=1)
        loss = self.loss_fn(pred, y_batch)

        self.optimizer.zero_grad()  # 梯度归零
        loss.backward()  # 求各个参数的梯度值
        self.optimizer.step()  # 误差反向传播修改参数

        self.global_step += 1

    def Select_action(self, obs):
        if random.random() < self.epsilon:
            act = random.randint(0, len(self.act_dim)-1)
        else:
            act = torch.argmax(self.model(torch.from_numpy(obs).float())).item()

        self.epsilon = max(0.1, self.epsilon - self.epsilon_decrement)
        return act


    def append(self, exp):
        self.buffer.append(exp)


    def main(self, Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave, U):
        k = 0
        x = []
        Total_tard = []
        TR = []
        for j in range(self.L):
            Total_reward = 0
            x.append(j)  # x=[1,2,3,...,L]
            print("-----------第", j + 1, "次训练------------")
            obs = [0 for i in range(len(self.obs_n))]
            obs = np.array(obs)
            done = False
            Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV, U)
            for i in range(O_num):
                k += 1
                if k <= 100:
                    at = random.randint(0, len(self.act_dim) - 1)
                if k > 100:
                    at = self.Select_action(obs)
                # at = self.Select_action(obs)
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
                if at == 6:
                    at_trans = Sit.rule7()
                if at == 7:
                    at_trans = Sit.rule8()
                if at == 8:
                    at_trans = Sit.rule9()
                # print('这是第', i, '道工序>>', '执行action:', at, ' ', '将工件', at_trans[0], '安排到机器', at_trans[1])
                Sit.scheduling(at_trans)
                obs_t = Sit.Features()
                obs_t = np.array(obs_t)
                r_t = Sit.reward()
                action = np.eye(9)[at]
                self.append((obs, action, r_t, obs_t, done))
                if k > self.batch_size:
                    self.replay()
                if i == O_num - 1:
                    done = True
                obs = obs_t
                Total_reward += r_t

            total_tadiness = 0
            Job = Sit.Jobs
            End = []
            for Ji in range(len(Job)):
                End.append(max(Job[Ji].End))
                if max(Job[Ji].End) > D[Ji]:
                    total_tadiness += abs(max(Job[Ji].End) - D[Ji])

            print('<<<<<<<<<-----------------total_tardiness:', total_tadiness/J_num, '------------------->>>>>>>>>>')
            Total_tard.append(total_tadiness/J_num)
            # print('<<<<<<<<<-----------------reward:', Total_reward, '------------------->>>>>>>>>>')
            # TR.append(Total_reward)

        torch.save(self.model.state_dict(), r'D:\资料\Algorithm\2024\dfjsp-agv\Lu_DDQN/param/model.pt')
        torch.save(self.target_model.state_dict(), r'D:\资料\Algorithm\2024\dfjsp-agv\Lu_DDQN/param/target_model.pt')
        np.save(r'D:\资料\Algorithm\2024\dfjsp-agv\Lu_DDQN\train_data/data', Total_tard)

Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
            M_num=10, Total_AGV=5, New_insert=20, E_ave=200, reload_filename=r'D:\资料\Algorithm\2024\dfjsp-agv\data/E_ave50/30_10_5.npy')
d = DDQN(O_num)
U = [random.choice(range(2)) for i in range(J_num)]

d.main(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave, U)