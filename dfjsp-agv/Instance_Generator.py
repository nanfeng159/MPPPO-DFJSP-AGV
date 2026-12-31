import random
import os
import numpy as np

Total_Machine = [5, 10, 20]  # 全部机器
Total_AGV = [3, 5, 10]  # AGV数量
machine_agv = {
    5: 3,
    10: 5,
    20: 10
}
# Initial_Job_num = 10  # 初始工件个数
Job_insert = [20, 50, 100]  # 工件新到达个数
DDT = [0.5, 1.0, 1.5]  # 工件紧急程度
E_ave = [50, 100, 200]  # 指数分布
w = [1, 2, 3]


def find_valid_indices_in_3d(processing_time):
    indices_3d = []
    for i, matrix in enumerate(processing_time):
        sub_matrix_indices = []
        for j, row in enumerate(matrix):
            row_indices = [k for k, value in enumerate(row) if value != -1.0]
            if row_indices:  # 如果该行有不等于-1的元素
                # sub_matrix_indices.append((i, j, row_indices))
                sub_matrix_indices.append(row_indices)
        if sub_matrix_indices:  # 如果该子矩阵有不等于-1的行
            indices_3d.append(sub_matrix_indices)
    return indices_3d


# 定义一个生成工业调度问题实例的函数
def instance_generator(M_num, Total_AGV, New_insert, E_ave, reload_filename):
    """
    生成工业调度问题的实例。

    参数:
    M_num: int, 可用的机器数量。
    Total_AGV: int, 总共的自动引导车辆数量。
    New_insert: int, 新插入的工作数量。
    E_ave: float, 平均到达时间。

    返回:
    tuple, 包含处理时间、到达时间、完成时间、机器数量、操作数量、工作优先级、总操作数量、工作数量、转移时间矩阵、工作紧急程度和AGV数量。
    """
    Initial_Job_num = 10
    # 初始化操作数量列表
    Op_num = [random.randint(2, 6) for i in range(New_insert + Initial_Job_num)]  # 操作数量
    # Op_num = [2 for i in range(New_insert + Initial_Job_num)]  # 操作数量

    # 生成每个工作的处理时间
    Processing_time = []  # 加工时间
    for i in range(New_insert + Initial_Job_num):
        Jon_i = []
        for j in range(Op_num[i]):
            k = random.randint(1, M_num - 2)
            # k = random.randint(1, M_num)
            T = list(range(M_num))
            random.shuffle(T)
            T = T[0:k + 1]
            O_i = list(np.ones(M_num) * (-1))
            for M_i in range(len(O_i)):
                if M_i in T:
                    O_i[M_i] = random.randint(1, 90)
            Jon_i.append(O_i)
        Processing_time.append(Jon_i)

    # 生成初始工作的到达时间
    A1 = [0 for i in range(Initial_Job_num)]  # 到达时间
    # 生成新插入工作的到达时间
    A = np.random.exponential(E_ave, size=New_insert)
    A = [int(A[i]) for i in range(len(A))]  # New Insert Job arrive time
    A1.extend(A)

    # 计算每个工作的总加工时间
    T_ij = []  # 平均加工时间
    for i in range(Initial_Job_num + New_insert):
        Tad = []
        for j in range(Op_num[i]):
            T_ijk = [k for k in Processing_time[i][j] if k != -1]
            Tad.append(sum(T_ijk) / len(T_ijk))
        T_ij.append(sum(Tad))

    # 生成每个工作的紧急程度
    Job_DDT = []
    for i in range(Initial_Job_num + New_insert):
        selected_emergency_level = random.choices(w, weights=w, k=1)[0]
        Job_DDT.append(selected_emergency_level)

    # 生成转移时间
    trans_time = []  # 转移时间
    # trans_time_mean = [random.randint(3, 20) for _ in range(M_num + 1)]
    trans_time_mean = [random.randint(3, 10) for _ in range(M_num + 1)]
    for i in range(M_num + 1):
        low_bound = max(3, round(trans_time_mean[i] * 0.8))
        # high_bound = min(20, round(trans_time_mean[i] * 1.2))
        high_bound = min(10, round(trans_time_mean[i] * 1.2))
        trans_time_ma = [random.randint(low_bound, high_bound) for _ in range(M_num + 1)]
        trans_time.append(trans_time_ma)
    # 转移时间矩阵
    matrix_trans_time = np.zeros((M_num + 1, M_num + 1), dtype=np.float32)
    for from_ma in range(M_num + 1):
        for to_ma in range(M_num + 1):
            if from_ma == to_ma:
                matrix_trans_time[from_ma][to_ma] = 0
            elif from_ma < to_ma:
                matrix_trans_time[from_ma][to_ma] = trans_time[from_ma][to_ma]
                matrix_trans_time[to_ma][from_ma] = trans_time[from_ma][to_ma]

    # 计算可用机器的索引
    available_machine_indices = find_valid_indices_in_3d(Processing_time)

    # 估计运输时间
    est_trans_time = []  # 估计运输时间
    for i in range(Initial_Job_num + New_insert):
        est_trans_time_i = []
        for j in range(Op_num[i]):
            if j == 0:  # 第一个操作
                trans_time_est = []
                for h in available_machine_indices[i][j]:
                    tr = matrix_trans_time[0][h + 1]
                    trans_time_est.append(tr)
                est_trans_time_i.append(sum(trans_time_est) / len(trans_time_est))
            else:
                trans_time_est = []
                for h in available_machine_indices[i][j]:
                    for k in available_machine_indices[i][j - 1]:
                        tr = matrix_trans_time[k + 1][h + 1]
                        if tr != 0:
                            trans_time_est.append(tr)
                est_trans_time_i.append(sum(trans_time_est) / len(available_machine_indices[i][j - 1]))
        est_trans_time.append(sum(est_trans_time_i))

    # 计算完成时间
    D1 = [int((T_ij[i] + est_trans_time[i]) * 1.0) for i in range(Initial_Job_num)]
    D = [int(A1[i] + (T_ij[i] + est_trans_time[i]) * 1.0) for i in
         range(Initial_Job_num, Initial_Job_num + New_insert)]
    D1.extend(D)

    # 总结操作数量
    O_num = sum(Op_num)  # 总操作数量
    # 工作数量和操作数量的字典
    J = dict(enumerate(Op_num))
    J_num = Initial_Job_num + New_insert

    # if (reload_filename is not None):
    #     print("RELOAD TEST", reload_filename)
    #     Processing_time, A1, D1, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, Total_AGV = np.load(
    #         reload_filename, allow_pickle=True)
    # else:
    #     # train not need
    #     if not os.path.exists('data/DDT_0.5/E_ave{}/'.format(E_ave)):
    #         os.makedirs('data/DDT_0.5/E_ave{}/'.format(E_ave))
    #     file_name = str(New_insert + Initial_Job_num) + '_' + str(M_num) + '_' + str(Total_AGV) + '.npy'
    #     print("BUILD TEST", file_name)
    #     np.save('data/DDT_0.5/E_ave{}/'.format(E_ave) + file_name,
    #             (Processing_time, A1, D1, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, Total_AGV))

    # 返回所有生成的数据
    return Processing_time, A1, D1, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, Total_AGV, New_insert, E_ave


# print(instance_generator(5, 10, 2, 50))
# Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, e_ave = instance_generator(
#     M_num=20, Total_AGV=10, New_insert=100, E_ave=100, reload_filename=None)
# print(Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV)


# for k, v in machine_agv.items():
#     for i in E_ave:
#         for h in Job_insert:
#             Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, e_ave = instance_generator(
#                 M_num=k, Total_AGV=v, New_insert=h, E_ave=i, reload_filename=None)
