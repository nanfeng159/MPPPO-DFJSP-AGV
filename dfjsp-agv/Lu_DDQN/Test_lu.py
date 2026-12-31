import random

import torch
import torch.nn as nn
from Lu_DDQN.lu_Job_shop import Situation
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

    def forward(self, x):
        return self.layers(x)

def main(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, U):
    hidden_size = 30
    model = DQN(8, hidden_size, 9)
    model.load_state_dict(torch.load(r'D:\资料\Algorithm\2024\dfjsp-agv\Lu_DDQN\param\model.pt'))

    Total_tard = []
    for j in range(1):
        obs = [0 for i in range(8)]
        obs = np.array(obs)
        Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV, U)
        for i in range(O_num):
            at = torch.argmax(model(torch.from_numpy(obs).float())).item()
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
            Sit.scheduling(at_trans)
            obs_t = Sit.Features()
            obs_t = np.array(obs_t)

            obs = obs_t
        total_tadiness = 0
        Job = Sit.Jobs
        End = []
        for Ji in range(len(Job)):
            End.append(max(Job[Ji].End))
            if max(Job[Ji].End) > D[Ji]:
                total_tadiness += abs(max(Job[Ji].End) - D[Ji])

        # print('<<<<<<<<<-----------------total_tardiness:', total_tadiness / J_num, '------------------->>>>>>>>>>')
        Total_tard.append(total_tadiness / J_num)
    # print(sum(Total_tard)/len(Total_tard))
    return sum(Total_tard)/len(Total_tard)


if __name__ == '__main__':
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200,
        reload_filename=r'D:\资料\Algorithm\2024\dfjsp-agv\data\DDT_1/E_ave50/30_5_3.npy')
    U = [random.choice(range(2)) for i in range(J_num)]
    main(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, U)
