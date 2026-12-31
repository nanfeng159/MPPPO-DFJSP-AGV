import torch
import torch.nn as nn
import time
import numpy as np
from Chang_DDQN.chang_Job_shop import Situation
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
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.layers(x)


def main(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, w_e, w_t,
         New_insert=0, E_ave=0):
    hidden_size = 30
    model = DQN(4, hidden_size, 4)
    model.load_state_dict(torch.load(r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Chang_DDQN\param\model.pt'))

    Total_tard = []
    step_times = []
    for j in range(1):
        obs = [0 for i in range(4)]
        obs = np.array(obs)
        Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV, w_e, w_t)

        # --- 核心计时开始 ---
        start_time = time.perf_counter()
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
            Sit.scheduling(at_trans)
            obs_t = Sit.Features()
            obs_t = np.array(obs_t)
            obs = obs_t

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
                total_tadiness += abs(max(Job[Ji].End) - D[Ji])

        Total_tard.append(total_tadiness / J_num)

    mean_val = sum(Total_tard) / len(Total_tard)
    min_val = min(Total_tard) if Total_tard else 0
    std_val = np.std(Total_tard) if len(Total_tard) > 1 else 0.0
    avg_time = sum(step_times) / len(step_times)

    return mean_val, min_val, std_val, avg_time


if __name__ == '__main__':
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200,
        reload_filename=r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\data\DDT_1/E_ave50/30_5_3.npy')
    random_numbers = np.random.uniform(low=1, high=2, size=J_num)
    w_t = random_numbers.tolist()
    random_numbers1 = np.random.uniform(low=1, high=1.5, size=J_num)
    w_e = random_numbers1.tolist()
    mean_val, min_val, std_val, avg_time = main(Processing_time, A, D, M_num, Op_num, J, O_num, J_num,
                                                matrix_trans_time, Job_DDT, total_AGV, w_e, w_t)
    print(f'Chang_DDQN - 均值: {mean_val:.2f}, 单步用时: {avg_time:.2f} ms')