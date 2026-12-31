import copy

from utils.read_file import Input
import numpy as np
import random
from Instance_Generator import find_valid_indices_in_3d

w = [1, 2, 3]


def read_data(path):
    input = Input(path)
    Processing_time, job_op_num = input.getMatrix()  # 工时间矩阵p_table：总的工序数*m；其中不能进行加工用-1表示，
    Processing_time1 = Processing_time.tolist()
    Machine_num = input.Mac_Num
    # 计算操作开始的下标
    num = copy.deepcopy(job_op_num)
    num.insert(0, 0)
    start_ope = np.cumsum(num)[:-1]
    # 操作结束下标
    end_ope = start_ope + job_op_num - 1
    Processing_time = []
    for i in range(len(job_op_num)):
        time = []
        for j in range(start_ope[i], end_ope[i] + 1):
           time.append(Processing_time1[j])
        Processing_time.append(time)
    return Processing_time, job_op_num, start_ope, end_ope, Machine_num


def instance_generator1(Total_AGV, New_insert, E_ave):
    # input = Input(r'D:\资料\Algorithm\2024\dfjsp-agv\public_data\fjsp_data\Kacem1.fjs')
    # # input = Input(r'D:\资料\Algorithm\2024\dfjsp-agv\public_data\fjsp_data\Mk1.fjs')
    # # input = Input(r'D:\资料\Algorithm\2024\dfjsp-agv\public_data\fjsp_data\fjsp1.txt')


    if New_insert != 0:
        # 初始作业
        Processing_time, job_op_num, start_ope, end_ope, Machine_num = read_data(
            r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\public_data\fjsp_data\examlpe2.fjs')
        # 新插入
        Processing_time1, job_op_num1, start_ope1, end_ope1, _ = read_data(
            r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\public_data\insert_job\new_job.fjs')
        Processing_time.extend(Processing_time1)
        Initial_Job_num = len(job_op_num)
        job_op_num.extend(job_op_num1)

    else:
        Processing_time, job_op_num, start_ope, end_ope, Machine_num = read_data(
            r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\public_data\fjsp_data\examlpe.fjs')
        # Processing_time, job_op_num, start_ope, end_ope, Machine_num = read_data(
        #     r'D:\资料\Algorithm\2024\dfjsp-agv\public_data\fjsp_data\Kacem1.fjs')

        Initial_Job_num = len(job_op_num)



    # 生成初始工作的到达时间
    A1 = [0 for i in range(Initial_Job_num)]  # 到达时间
    # 生成新插入工作的到达时间
    # A = np.random.exponential(E_ave, size=New_insert)
    A = np.array([12, 32])
    A = [int(A[i]) for i in range(len(A))]  # New Insert Job arrive time
    A1.extend(A)
    # print(A1)
    # 计算每个工作的总加工时间
    T_ij = []  # 平均加工时间
    for i in range(Initial_Job_num + New_insert):
        Tad = []
        for j in range(job_op_num[i]):
            T_ijk = [k for k in Processing_time[i][j] if k != -1]
            Tad.append(sum(T_ijk) / len(T_ijk))
        T_ij.append(sum(Tad))

    # 生成每个工作的紧急程度
    Job_DDT = []
    for i in range(Initial_Job_num + New_insert):
        selected_emergency_level = random.choices(w, weights=w, k=1)[0]
        Job_DDT.append(selected_emergency_level)

    # 转移时间
    # path = r'D:\资料\Algorithm/2024\dfjsp-agv\public_data/trans_time/' + str(
    #     Machine_num) + '_' + 'machine_layout' + '.txt'

    path = r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\public_data/trans_time/3.txt'

    matrix_trans_time = np.loadtxt(path)

    # 计算可用机器的索引
    available_machine_indices = find_valid_indices_in_3d(Processing_time)

    # 估计运输时间
    est_trans_time = []  # 估计运输时间
    for i in range(Initial_Job_num + New_insert):
        est_trans_time_i = []
        for j in range(job_op_num[i]):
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
    # D1 = [int((T_ij[i] + est_trans_time[i]) * random.uniform(1, 2)) for i in range(Initial_Job_num)]
    # D = [int(A1[i] + (T_ij[i] + est_trans_time[i]) * random.uniform(0.5, 1.5)) for i in
    #      range(Initial_Job_num, Initial_Job_num + New_insert)]
    D1 = [int((T_ij[i] + est_trans_time[i]) * 1) for i in range(Initial_Job_num)]
    D = [int(A1[i] + (T_ij[i] + est_trans_time[i]) * 1.5) for i in
         range(Initial_Job_num, Initial_Job_num + New_insert)]
    D1.extend(D)
    # 总结操作数量
    O_num = sum(job_op_num)  # 总操作数量
    # 工作数量和操作数量的字典
    J = dict(enumerate(job_op_num))
    J_num = Initial_Job_num + New_insert

    return Processing_time, A1, D1, Machine_num, job_op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, Total_AGV, New_insert, E_ave


# instance_generator1(2, 2, 50)
