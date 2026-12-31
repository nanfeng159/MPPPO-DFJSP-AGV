import numpy as np
import random
from Object_for_FJSP import Object
from Instance_Generator import find_valid_indices_in_3d


def calculate_average(values):
    """计算平均值"""
    return np.mean(values)


class Situation:
    def __init__(self, J_num, M_num, O_num, J, Processing_time, D, Ai, matrix_trans_time, Job_DDT, Total_AGV):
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



        self.order_job = []
        self.order_machine = []
        self.order_start = []
        self.order_PT = []
        self.order_agv = []
        self.order_agv_start = []
        self.order_agv_PT = []
        self.order_job_agv = []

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

        self.MT_last = self.MT()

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
        K = 0
        for uk in self.UK:
            K += np.square(uk - U_ave)
        # 2 机器的使用率标准差
        U_std = np.sqrt(K / self.M_num)
        # 3 平均工序完成率
        CRO_ave = sum(self.OP) / self.O_num
        # 4 平均工件工序完成率
        CRJ_ave = sum(self.CRJ) / self.J_num
        K = 0
        for uk in self.CRJ:
            K += np.square(uk - CRJ_ave)
        # 5 工件工序完成率标准差
        CRJ_std = np.sqrt(K / self.J_num)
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

        return [U_ave, U_std, CRO_ave, CRJ_ave, CRJ_std, Tard_e, Tard_a]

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

    def last_op_time(self, i):
        try:
            last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
        except:
            last_ot = 0
        return last_ot

    def remain_time(self, T_cur, Tard_Job, OP, J):
        T_ijave = []
        for i in Tard_Job:
            Tad = []
            Tad_tran = []
            for j in range(OP[i], J[i]):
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
            T_ijave.append((T_cur + sum(Tad) + sum(Tad_tran) - self.D[i]))
        Job_i = Tard_Job[np.argmax(T_ijave)]
        return Job_i

    def rule1(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        # Tard_Job:不能按期完成的工件
        Tard_Job = [i for i in range(self.J_num) if
                    self.OP[i] < self.J[i] and self.D[i] < max(T_cur, self.last_op_time(i))]
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        if Tard_Job == []:
            Job_i = UC_Job[
                np.argmin(
                    [(self.D[i] - max(T_cur, self.last_op_time(i))) / (self.J[i] - self.OP[i]) for i
                     in UC_Job]
                )
            ]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time
        # print(A_ij)
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                C_ij += self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]))
            else:
                Mk.append(9999)
        # print('This is from rule 1:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 1:',Machine)

        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

    def rule2(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        # Tard_Job:不能按期完成的工件
        Tard_Job = [i for i in range(self.J_num) if
                    self.OP[i] < self.J[i] and self.D[i] < max(T_cur, self.last_op_time(i))]
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        if Tard_Job == []:
            T_ijave = []
            for i in UC_Job:
                Tad = []
                Tad_tran = []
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
                T_ijave.append(sum(Tad) + sum(Tad_tran))
            Job_i = UC_Job[
                np.argmin(
                    [(self.D[i] - max(T_cur, self.last_op_time(i))) / (T_ijave[UC_Job.index(i)]) for i
                     in UC_Job]
                )
            ]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time
        # print(A_ij)
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                C_ij += self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]))
            else:
                Mk.append(9999)
        # print('This is from rule 2:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 2:',Machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

    def rule3(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        # Tard_Job:不能按期完成的工件
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        T_ijave = []
        for i in UC_Job:
            Tad = []
            Tad_tran = []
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
            T_ijave.append(T_cur + sum(Tad) + sum(Tad_tran) - self.D[i])
        Job_i = UC_Job[np.argmax(T_ijave)]
        On = len(self.Jobs[Job_i].End)
        if random.random() < 0.5:
            U = []
            for i in range(len(self.UK)):
                if self.Processing_time[Job_i][On][i] == -1:
                    U.append(9999)
                else:
                    U.append(self.UK[i])
            Machine = np.argmin(U)
        else:
            MT = []
            for j in range(self.M_num):
                if self.Processing_time[Job_i][On][j] == -1:
                    MT.append(9999)
                else:
                    MT.append(sum(self.Machines[j].T))
            Machine = np.argmin(MT)
        # print('This is from rule 3:',Machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

    def rule4(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        Job_i = random.choice(UC_Job)
        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                C_ij += self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]))
            else:
                Mk.append(9999)
        # print('This is from rule 4:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 4:',Machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

    def rule5(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        # Tard_Job:不能按期完成的工件
        Tard_Job = [i for i in range(self.J_num) if self.OP[i] < self.J[i] and self.D[i] < T_cur]
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        if Tard_Job == []:
            Job_i = UC_Job[np.argmin(
                [self.CRJ[i] * (self.D[i] - max(T_cur, self.last_op_time(i))) for i in UC_Job])]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                C_ij += self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]))
            else:
                Mk.append(9999)
        # print('This is from rule 5:',Mk)
        Machine = np.argmin(Mk)
        # print('This is from rule 5:',Machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

    def rule6(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        T_ijave = []
        for i in UC_Job:
            Tad = []
            Tad_tran = []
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
            T_ijave.append(T_cur + sum(Tad) + sum(Tad_tran) - self.D[i])
        Job_i = UC_Job[np.argmax(T_ijave)]
        try:
            C_ij = max(self.Jobs[Job_i].End)
        except:
            C_ij = self.A[Job_i]  # 工件i的arrival time
        A_ij = self.A[Job_i]  # 工件i的arrival time
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for i in range(len(self.CTK)):
            if self.Processing_time[Job_i][On][i] != -1:
                C_ij += self.Processing_time[Job_i][On][i]
                Mk.append(max(C_ij, A_ij, self.CTK[i]))
            else:
                Mk.append(9999)
        Machine = np.argmin(Mk)
        # print('this is from rule 6:',Mk)
        # print('This is from rule 6:',Machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Job_i, Machine, AGV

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
                self.order_agv_start.append(max(last_ot, last_at))
                self.order_agv_PT.append(trans_time)
                self.order_agv.append(agv_i)
                self.order_job_agv.append(job_i)
            else:
                a = max(last_ot, last_at)
                if self.A[job_i] >= a:
                    start_trans = self.A[job_i]
                else:
                    start_trans = a
                self.Agv[agv_i]._add(start_trans, trans_time + start_trans, job_i, trans_time)
                self.order_agv_start.append(start_trans)
                self.order_agv_PT.append(trans_time)
                self.order_agv.append(agv_i)
                self.order_job_agv.append(job_i)
            Start_time = max(last_mt, max(self.Agv[agv_i].End))
        else:
            Start_time = last_mt

        PT = self.Processing_time[job_i][O_n][mac_i]  # 工序加工时间
        end_time = Start_time + PT

        self.Machines[mac_i]._add(Start_time, end_time, job_i, PT)
        self.Jobs[job_i]._add(Start_time, end_time, mac_i, PT)

        self.order_job.append(job_i)
        self.order_machine.append(mac_i)
        self.order_start.append(Start_time)
        self.order_PT.append(PT)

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
        # 延迟
        Mt_now = self.MT()
        rt1 = self.MT_last - Mt_now
        self.MT_last = Mt_now
        return rt1

    def MT(self):
        tard_time = 0
        T_cur = sum(self.CTK) / self.M_num
        for i in range(self.J_num):
            if self.OP[i] == self.J[i]:
                if max(self.Jobs[i].End) <= self.D[i]:
                    tard_time += 0
                else:
                    tard_time += (max(self.Jobs[i].End) - self.D[i])
            else:
                if T_cur <= self.D[i]:
                    tard_time += 0
                else:
                    tard_time += (T_cur - self.D[i])
        MT_t = tard_time / self.J_num
        return MT_t

    def decode_job(self):
        machine_operations = [[] for i in range(self.M_num)]
        indexes = [0] * self.J_num
        for i in range(len(self.order_job)):
            name_task = "{}-{}".format(self.order_job[i] + 1, indexes[self.order_job[i]] + 1)
            machine_operations[self.order_machine[i]].append((name_task, self.order_PT[i], self.order_start[i]))
            indexes[self.order_job[i]] += 1
        return machine_operations

    def decode_agv(self):
        agv_operations = [[] for i in range(self.AGV)]
        indexes = [0] * self.J_num
        for i in range(len(self.order_agv)):
            name_task = "{}-{}".format(self.order_job_agv[i] + 1, indexes[self.order_job_agv[i]] + 1)
            agv_operations[self.order_agv[i]].append((name_task, self.order_agv_PT[i], self.order_agv_start[i]))
            indexes[self.order_job_agv[i]] += 1
        return agv_operations

    def translate_decoded_to_gantt(self, machine_operations, agv_operations):
        data = {}

        for idx, machine in enumerate(machine_operations):
            machine_name = "Machine-{}".format(idx + 1)
            operations = []
            for operation in machine:
                operations.append([operation[2], operation[2] + operation[1], operation[0]])

            data[machine_name] = operations

        for idx, machine in enumerate(agv_operations):
            machine_name = "AGV-{}".format(idx + 1)
            operations = []
            for operation in machine:
                operations.append([operation[2], operation[2] + operation[1], operation[0]])

            data[machine_name] = operations

        return data