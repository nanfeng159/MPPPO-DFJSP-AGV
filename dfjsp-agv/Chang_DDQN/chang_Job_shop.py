import copy

import numpy as np
import random
from Object_for_FJSP import Object
from Instance_Generator import find_valid_indices_in_3d


def calculate_average(values):
    """计算平均值"""
    return np.mean(values)


class Situation:
    def __init__(self, J_num, M_num, O_num, J, Processing_time, D, Ai, matrix_trans_time, Job_DDT, Total_AGV, w_e, w_t):
        self.A = Ai  # 工件到达时间
        self.D = D  # 交货期
        self.O_num = O_num  # 工序总数
        self.M_num = M_num  # 机器数
        self.J_num = J_num  # 工件数
        self.J = J  # 工件对应的工序数
        self.Processing_time = Processing_time  # 加工时间
        self.matrix_trans_time = matrix_trans_time
        self.Job_DDT = Job_DDT
        self.AGV = Total_AGV

        self.w_e = w_e
        self.w_t = w_t

        # 工件集：
        self.Jobs = []
        for i in range(J_num):
            F = Object(i)
            self.Jobs.append(F)
        # 机器集
        self.Machines = []
        for i in range(M_num):
            F = Object(i)
            self.Machines.append(F)
        #  AGV
        self.Agv = []
        for i in range(self.AGV):
            F = Object(i)
            self.Agv.append(F)

        self.CTK = [0 for i in range(M_num)]  # 各机器上最后一道工序的完工时间列表
        self.OP = [0 for i in range(J_num)]  # 各工件的已加工工序数列表
        self.CRJ = [0 for i in range(J_num)]  # 工件完工率

        self.UK = [0 for i in range(M_num)]  # 各机器的实际使用率
        self.use_time = [0 for i in range(M_num)]  # 机器工作时间

        self.UK_agv = [0 for i in range(self.AGV)]  # 各AGV的实际使用率
        self.use_time_agv = [0 for i in range(self.AGV)]  # AGV工作时间
        self.CTK_agv = [0 for i in range(self.AGV)]  # 各AGV最后一道工序运输结束时间列表
        self.location = [-1 for i in range(self.AGV)]  # AGV位置

        Cmax = self.c_max()
        goal = 0
        for i in range(self.J_num):
            goal += (self.w_e[i] * max(self.D[i] - Cmax[i], 0) + self.w_t[i] * max(Cmax[i] - self.D[i], 0))
        self.goal = goal


    def _Update(self, Job, Machine, AGV):
        self.CTK[Machine] = max(self.Machines[Machine].End)
        self.OP[Job] += 1
        self.CRJ[Job] = self.OP[Job] / self.J[Job]

        self.UK[Machine] = sum(self.Machines[Machine].T) / self.CTK[Machine]
        self.use_time[Machine] = sum(self.Machines[Machine].T)

        self.CTK_agv[AGV] = max(self.Agv[AGV].End)
        self.UK_agv[AGV] = sum(self.Agv[AGV].T) / self.CTK_agv[AGV]
        self.use_time_agv[AGV] = sum(self.Agv[AGV].T)

        self.location[AGV] = Machine

    def Features(self):
        # 1 机器平均利用率
        U_ave = sum(self.UK) / self.M_num
        # 6 Estimated tardiness rate Tard_e
        T_cur = calculate_average(self.CTK)
        n_tard, n_left = 0, 0
        for i in range(self.J_num):
            if self.J[i] > self.OP[i]:
                n_left += (self.J[i] - self.OP[i])
                T_left = 0
                T_left_tran = 0
                for j in range(self.OP[i], self.J[i]):
                    M_ij = [k for k in self.Processing_time[i][j] if k > 0]
                    T_left += sum(M_ij) / len(M_ij)
                    # 剩余操作平均运输时间
                    available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
                    trans_time_set = []
                    for h in available_machine_indices[i][j]:
                        for k in available_machine_indices[i][j - 1]:
                            tr = self.matrix_trans_time[k + 1][h + 1]
                            if tr != 0:
                                trans_time_set.append(tr)
                    T_left_tran += (sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
                    if T_left + T_cur + T_left_tran > self.D[i]:  # 估计是否超期
                        n_tard += (self.J[i] - j)
        try:
            Tard_e = n_tard / n_left
        except:
            Tard_e = 9999
        # # 实际迟到率
        n_tard, n_left = 0, 0
        for i in range(self.J_num):
            if self.J[i] > self.OP[i]:
                n_left += (self.J[i] - self.OP[i])
                if self.Jobs[i].End and self.Jobs[i].End[-1] > self.D[i]:
                    n_tard += (self.J[i] - self.OP[i])
        try:
            Tard_a = n_tard / n_left
        except:
            Tard_a = 9999

        P = [0 for i in range(self.J_num)]
        P_1 = [1 for i in range(self.J_num)]
        for i in range(self.J_num):
            if self.OP[i] < self.J[i]:
                T_left = 0
                T_left_tran = 0
                for j in range(self.OP[i], self.J[i]):
                    M_ij = [k for k in self.Processing_time[i][j] if k > 0]
                    t_ij = sum(M_ij) / len(M_ij)
                    T_left += t_ij
                    # 剩余操作平均运输时间
                    available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
                    trans_time_set = []
                    for h in available_machine_indices[i][j]:
                        for k in available_machine_indices[i][j - 1]:
                            tr = self.matrix_trans_time[k + 1][h + 1]
                            if tr != 0:
                                trans_time_set.append(tr)
                    T_left_tran += (sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
                try:
                    last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
                except:
                    last_ot = 0
                if last_ot > self.D[i]:
                    P[i] = self.w_t[i] * (last_ot + T_left + T_left_tran - self.D[i])
                    P_1[i] = self.w_e[i] * (last_ot + T_left + T_left_tran - self.D[i]) + 10
                if last_ot + T_left + T_left_tran <= self.D[i]:
                    P[i] = self.w_t[i] * (self.D[i] - T_left - T_left_tran - last_ot)
                    P_1[i] = self.w_e[i] * (self.D[i] - T_left - T_left_tran - last_ot) + 10
        P_a = sum(P)/sum(P_1)

        return U_ave, Tard_e, Tard_a, P_a

    def agv_rule2(self, Job_i, Machine):
        trans_time = []
        for i in range(self.AGV):
            location_now = self.location[i]
            if location_now == -1:
                empyt_time = 0
                load_time = self.matrix_trans_time[location_now + 1][Machine + 1]
                trans_time.append(empyt_time + load_time)
            else:
                if self.Jobs[Job_i].assign_for:
                    Machine_last = self.Jobs[Job_i].assign_for[-1]
                    empyt_time = self.matrix_trans_time[location_now + 1][Machine_last + 1]
                    load_time = self.matrix_trans_time[Machine_last + 1][Machine + 1]
                    trans_time.append(empyt_time + load_time)
                else:
                    empyt_time = self.matrix_trans_time[location_now + 1][0]
                    load_time = self.matrix_trans_time[0][Machine + 1]
                    trans_time.append(empyt_time + load_time)
        AGV = np.argmin(trans_time)
        return AGV

    def rule1(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        T_cur = sum(self.CTK) / self.M_num
        Job_i = UC_Job[np.argmin([(self.D[i] - T_cur) for i in UC_Job])]

        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time

        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                t_ij = self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]) + t_ij)
            else:
                Mk.append(9999)
        # print('This is from rule 1:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 1:',Machine)

        AGV = self.agv_rule2(Job_i, Machine)

        return Job_i, Machine, AGV

    def rule2(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        goal = []
        for i in UC_Job:
            if self.OP[i] < self.J[i]:
                T_left = 0
                T_left_tran = 0
                for j in range(self.OP[i], self.J[i]):
                    M_ij = [k for k in self.Processing_time[i][j] if k > 0]
                    t_ij = sum(M_ij) / len(M_ij)
                    T_left += t_ij
                    # 剩余操作平均运输时间
                    available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
                    trans_time_set = []
                    for h in available_machine_indices[i][j]:
                        for k in available_machine_indices[i][j - 1]:
                            tr = self.matrix_trans_time[k + 1][h + 1]
                            if tr != 0:
                                trans_time_set.append(tr)
                    T_left_tran += (sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
                goal.append(T_left + T_left_tran)
        Job = UC_Job[np.argmax(goal)]

        try:
            C_ij = max(self.Jobs[Job].End)
        except:
            C_ij = self.A[Job]  # 工件i的arrival time
        A_ij = self.A[Job]  # 工件i的arrival time

        On = len(self.Jobs[Job].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job][On][i] != -1:
                t_ij = self.Processing_time[Job][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]) + t_ij)
            else:
                Mk.append(9999)
        # print('This is from rule 1:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 1:',Machine)

        AGV = self.agv_rule2(Job, Machine)

        return Job, Machine, AGV


    def rule3(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        goal = []
        for i in UC_Job:
            a = 0.2 * self.w_e[i] + 0.8 * self.w_t[i]
            goal.append(a)
        Job = UC_Job[np.argmax(goal)]

        try:
            C_ij = max(self.Jobs[Job].End)
        except:
            C_ij = self.A[Job]  # 工件i的arrival time
        A_ij = self.A[Job]  # 工件i的arrival time

        On = len(self.Jobs[Job].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job][On][i] != -1:
                t_ij = self.Processing_time[Job][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]) + t_ij)
            else:
                Mk.append(9999)
        # print('This is from rule 1:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 1:',Machine)

        AGV = self.agv_rule2(Job, Machine)

        return Job, Machine, AGV

    def rule4(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        goal = []
        for i in UC_Job:
            if self.OP[i] < self.J[i]:
                T_left = 0
                T_left_tran = 0
                for j in range(self.OP[i], self.J[i]):
                    M_ij = [k for k in self.Processing_time[i][j] if k > 0]
                    t_ij = sum(M_ij) / len(M_ij)
                    T_left += t_ij
                    # 剩余操作平均运输时间
                    available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
                    trans_time_set = []
                    for h in available_machine_indices[i][j]:
                        for k in available_machine_indices[i][j - 1]:
                            tr = self.matrix_trans_time[k + 1][h + 1]
                            if tr != 0:
                                trans_time_set.append(tr)
                    T_left_tran += (sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
                goal.append(T_left + T_left_tran)
        Job = UC_Job[np.argmin(goal)]

        try:
            C_ij = max(self.Jobs[Job].End)
        except:
            C_ij = self.A[Job]  # 工件i的arrival time
        A_ij = self.A[Job]  # 工件i的arrival time

        On = len(self.Jobs[Job].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job][On][i] != -1:
                t_ij = self.Processing_time[Job][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]) + t_ij)
            else:
                Mk.append(9999)
        # print('This is from rule 1:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 1:',Machine)

        AGV = self.agv_rule2(Job, Machine)

        return Job, Machine, AGV

    def scheduling(self, action):
        job_i, mac_i, agv_i = action[0], action[1], action[2]
        O_n = len(self.Jobs[job_i].End)  # 当前作业对应的操作
        try:
            last_ot = max(self.Jobs[job_i].End)  # 上道工序加工时间
        except:
            last_ot = 0
        try:
            last_mt = max(self.Machines[mac_i].End)  # 机器最后完工时间
        except:
            last_mt = 0
        try:
            last_at = max(self.Agv[agv_i].End)  # AGV最后完工时间
        except:
            last_at = 0

        empty_time, load_time = 0, 0
        location_now = self.location[agv_i]
        if location_now == -1:
            load_time = self.matrix_trans_time[0][mac_i + 1]
        else:
            if self.Jobs[job_i].assign_for:
                Machine_last = self.Jobs[job_i].assign_for[-1]
                empty_time = self.matrix_trans_time[location_now + 1][Machine_last + 1]
                load_time = self.matrix_trans_time[Machine_last + 1][mac_i + 1]
            else:
                empty_time = self.matrix_trans_time[location_now + 1][0]
                load_time = self.matrix_trans_time[0][mac_i + 1]
        trans_time = empty_time + load_time

        if load_time != 0:
            if self.Jobs[job_i].End:  # 判断是否第一个操作
                self.Agv[agv_i]._add(max(last_ot, last_at), trans_time + max(last_ot, last_at), job_i, trans_time)

            else:
                a = max(last_ot, last_at)
                if self.A[job_i] >= a:
                    start_trans = self.A[job_i]
                else:
                    start_trans = a
                self.Agv[agv_i]._add(start_trans, trans_time + start_trans, job_i, trans_time)

            Start_time = max(last_mt, max(self.Agv[agv_i].End))
        else:
            Start_time = last_mt

        PT = self.Processing_time[job_i][O_n][mac_i]  # 工序加工时间
        end_time = Start_time + PT

        self.Machines[mac_i]._add(Start_time, end_time, job_i, PT)
        self.Jobs[job_i]._add(Start_time, end_time, mac_i, PT)

        self._Update(job_i, mac_i, agv_i)

    # def reward(self, Ta_t, Te_t, Ta_t1, Te_t1, U_t, U_t1):
    #     '''
    #            :param Ta_t: Tard_a(t)
    #            :param Te_t: Tard_e(t)
    #            :param Ta_t1: Tard_a(t+1)
    #            :param Te_t1: Tard_e(t+1)
    #            :param U_t: U_ave(t)
    #            :param U_t1: U_ave(t+1)
    #            :return: reward
    #     '''
    #     if Ta_t1 < Ta_t:
    #         rt = 1
    #     else:
    #         if Ta_t1 > Ta_t:
    #             rt = -1
    #         else:
    #             if Te_t1 < Te_t:
    #                 rt = 1
    #             else:
    #                 if Te_t1 > Te_t:
    #                     rt = -1
    #                 else:
    #                     if U_t1 > U_t:
    #                         rt = 1
    #                     else:
    #                         if U_t1 > 0.95 * U_t:
    #                             rt = 0
    #                         else:
    #                             rt = -1
    #     return rt

    def reward(self):
        # 完工时间
        Cmax = self.c_max()
        goal = 0
        for i in range(self.J_num):
            goal += (self.w_e[i] * max(self.D[i] - Cmax[i], 0) + self.w_t[i] * max(Cmax[i] - self.D[i], 0))
        r_t = self.goal - goal
        self.goal = goal
        return r_t

    def c_max(self):
        makespan = []
        for i in range(self.J_num):
            Tad = []
            Tad_tran = []
            last_op = self.last_op_time(i)  # 上一个操作完工时间
            for j in range(self.OP[i], self.J[i]):
                T_ijk = [k for k in self.Processing_time[i][j] if k != -1]
                Tad.append(sum(T_ijk) / len(T_ijk))
                available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
                trans_time_set = []
                for h in available_machine_indices[i][j]:
                    for k in available_machine_indices[i][j - 1]:
                        tr = self.matrix_trans_time[k + 1][h + 1]
                        if tr != 0:
                            trans_time_set.append(tr)
                Tad_tran.append(sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
            makespan.append(last_op + sum(Tad) + sum(Tad_tran))
        # return max(makespan)
        return makespan

    def last_op_time(self, i):
        try:
            last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
        except:
            last_ot = 0
        return last_ot