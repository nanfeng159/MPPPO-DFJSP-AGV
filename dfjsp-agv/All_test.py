import random
import numpy as np
import statistics
import os
import time
from Test import Test
from Test_SA import Test_SA  # 引入单策略组合测试
from Test_E2E import Test_E2E  # 引入无规则库端到端测试
from Instance_Generator import instance_generator
from Luo_DQN.Test_ppo import Test_luo as luo
from Chang_DDQN.Test_ppo import Test_chang as chang
from yuan.Test_ppo import Test as yuan

# 定义需要全量遍历的工况组合
Total_Machine = [5, 10, 20]
Total_AGV = [3, 5, 10]
machine_agv = {5: 3, 10: 5, 20: 10}
Job_insert = [20, 50, 100]
E_ave = [50, 100, 200]


def calculate_mean(data):
    return statistics.mean(data) if data else 0


def calculate_std(data):
    return statistics.stdev(data) if len(data) > 1 else 0


def main(M_num, Total_AGV, New_insert, E_ave):
    # 记录迟到目标值
    mean_our_list, mean_luo_list, mean_chang_list = [], [], []
    mean_yuan_list, mean_sa_list, mean_e2e_list = [], [], []

    # 新增：记录算法平均决策时间 (ms)
    time_our_list, time_luo_list, time_chang_list = [], [], []
    time_yuan_list, time_sa_list, time_e2e_list = [], [], []

    # 统一生成本测试轮次的环境实例（保证绝对的对比公平）
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=M_num, Total_AGV=Total_AGV, New_insert=New_insert, E_ave=E_ave, reload_filename=None)

    random_numbers = np.random.uniform(low=1, high=2, size=J_num)
    w_t = random_numbers.tolist()
    random_numbers1 = np.random.uniform(low=1, high=1.5, size=J_num)
    w_e = random_numbers1.tolist()

    # 约束测试次数
    if New_insert == 100:
        m = 2
    else:
        m = 10

    # 循环测试推演
    for i in range(m):
        # 1. 本文方法 MPPPO
        mean_our, _, _, time_our = Test(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                        Job_DDT, total_AGV, New_insert, E_ave)
        mean_our_list.append(mean_our)
        time_our_list.append(time_our)

        # 2. 基线 Luo_DQN
        mean_luo, _, _, time_luo = luo(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                       Job_DDT, total_AGV, New_insert, E_ave)
        mean_luo_list.append(mean_luo)
        time_luo_list.append(time_luo)

        # 3. 基线 Chang_DDQN
        mean_chang, _, _, time_chang = chang(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                             Job_DDT, total_AGV, w_e, w_t, New_insert, E_ave)
        mean_chang_list.append(mean_chang)
        time_chang_list.append(time_chang)

        # 4. 基线 Yuan_DDQN
        mean_yuan, _, _, time_yuan = yuan(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                          Job_DDT, total_AGV, New_insert, E_ave)
        mean_yuan_list.append(mean_yuan)
        time_yuan_list.append(time_yuan)

        # 5. 新基线 SA-PPO
        mean_sa, _, _, time_sa = Test_SA(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                         Job_DDT, total_AGV, New_insert, E_ave)
        mean_sa_list.append(mean_sa)
        time_sa_list.append(time_sa)

        # 6. 新基线 E2E-MAPPO
        mean_e2e, _, _, time_e2e = Test_E2E(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time,
                                            Job_DDT, total_AGV, New_insert, E_ave)
        mean_e2e_list.append(mean_e2e)
        time_e2e_list.append(time_e2e)

    # 规范化输出打印，格式为：[目标值] 平均数/标准差 | [实时性] 平均决策用时 (ms)
    print(f'=== E_ave: {E_ave} | 机器数量: {M_num} | AGV数量: {Total_AGV} | 新插入工件: {New_insert} ===')
    print(f"{'Method':<12} | {'Tardiness (Mean/Std)':<25} | {'Decision Time (ms/step)'}")
    print("-" * 65)
    print(
        f"{'MPPPO':<12} | {calculate_mean(mean_our_list):>7.1f} / {calculate_std(mean_our_list):<13.1f} | {calculate_mean(time_our_list):.2f} ms")
    print(
        f"{'Luo_DQN':<12} | {calculate_mean(mean_luo_list):>7.1f} / {calculate_std(mean_luo_list):<13.1f} | {calculate_mean(time_luo_list):.2f} ms")
    print(
        f"{'Chang_DDQN':<12} | {calculate_mean(mean_chang_list):>7.1f} / {calculate_std(mean_chang_list):<13.1f} | {calculate_mean(time_chang_list):.2f} ms")
    print(
        f"{'Yuan_DDQN':<12} | {calculate_mean(mean_yuan_list):>7.1f} / {calculate_std(mean_yuan_list):<13.1f} | {calculate_mean(time_yuan_list):.2f} ms")
    print(
        f"{'SA-PPO':<12} | {calculate_mean(mean_sa_list):>7.1f} / {calculate_std(mean_sa_list):<13.1f} | {calculate_mean(time_sa_list):.2f} ms")
    print(
        f"{'E2E-MAPPO':<12} | {calculate_mean(mean_e2e_list):>7.1f} / {calculate_std(mean_e2e_list):<13.1f} | {calculate_mean(time_e2e_list):.2f} ms")
    print('=================================================================\n')


if __name__ == '__main__':
    for e_ave in E_ave:
        for k, v in machine_agv.items():
            for j in Job_insert:
                main(k, v, j, e_ave)