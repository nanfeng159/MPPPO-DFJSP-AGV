import numpy as np
import random
from Object_for_FJSP import Object
from Instance_Generator import find_valid_indices_in_3d


def calculate_average(values):
    """计算平均值"""
    return np.mean(values)


class Situation:
    def __init__(self, J_num, M_num, O_num, J, Processing_time, D, Ai, matrix_trans_time, Job_DDT, Total_AGV, U):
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
        self.U = U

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

        # 6 Estimated tardiness rate Tard_e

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

        U_Nt = 0
        U_Ct = 0
        for i in range(self.J_num):
            if self.U[i] == 0:
                continue
            else:
                U_Nt += 1
                if self.OP[i] == self.J[i]:
                    U_Ct += 1
        CUJ = U_Ct / U_Nt

        Uj = 0
        for i in range(self.J_num):
            if self.OP[i] == self.J[i]:
                Uj += 1
        CRJ = Uj / self.J_num

        UON = 0
        UOC = 0
        for i in range(self.J_num):
            if self.U[i] == 0:
                continue
            else:
                UON += self.J[i]
                UOC += self.OP[i]
        CUO = UOC / UON

        return U_ave, U_std, CRO_ave, CRJ_ave, Tard_a, CUJ, CRJ, CUO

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

    def job_1(self):
        T_cur = sum(self.CTK) / self.M_num
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        Job_i = UC_Job[np.argmin([(self.D[i] - T_cur) for i in UC_Job])]
        return Job_i

    def job_2(self):
        time = []
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        for i in UC_Job:
            if self.J[i] > self.OP[i]:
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
                time.append(T_left + T_left_tran)
        Job_i = UC_Job[np.argmax(time)]
        return Job_i

    def job_3(self):
        time = []
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        for i in UC_Job:
            try:
                last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
            except:
                last_ot = 0
            time.append(last_ot)
        Job_i = UC_Job[np.argmin(time)]
        return Job_i

    def job_4(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        time = []
        for i in range(self.J_num):
            if self.J[i] > self.OP[i]:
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
                time.append(T_left + T_left_tran)
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]

        Tard_Job = [i for i in range(self.J_num) if
                    self.OP[i] < self.J[i] and self.D[i] < max(T_cur, self.last_op_time(i))]
        if Tard_Job == []:
            Job_i = random.choice(UC_Job)
        else:
            Job_i = Tard_Job[np.argmax(time[i] + T_cur - self.D[i] for i in Tard_Job)]

        return Job_i

    def machine_1(self, Job_i):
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
        AGV = self.agv_rule2(Job_i, Machine)
        return Machine, AGV

    def machine_2(self, Job_i):
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for k in range(self.M_num):
            if self.Processing_time[Job_i][On][k] != -1:
                Mk.append(1)
            else:
                Mk.append(0)
        available_machine = []
        for i in range(len(Mk)):
            if Mk[i] == 0:
                available_machine.append(9999)
            else:
                available_machine.append(self.use_time[i])

        Machine = np.argmin(available_machine)
        AGV = self.agv_rule2(Job_i, Machine)
        return Machine, AGV

    def rule1(self):
        Job = self.job_1()
        Machine, AGV = self.machine_1(Job)
        return Job, Machine, AGV

    def rule2(self):
        Job = self.job_1()
        Machine, AGV = self.machine_2(Job)
        return Job, Machine, AGV

    def rule3(self):
        Job = self.job_2()
        Machine, AGV = self.machine_1(Job)
        return Job, Machine, AGV

    def rule4(self):
        Job = self.job_2()
        Machine, AGV = self.machine_2(Job)
        return Job, Machine, AGV

    def rule5(self):
        Job = self.job_3()
        Machine, AGV = self.machine_1(Job)
        return Job, Machine, AGV

    def rule6(self):
        Job = self.job_3()
        Machine, AGV = self.machine_2(Job)
        return Job, Machine, AGV

    def rule7(self):
        Job = self.job_4()
        Machine, AGV = self.machine_1(Job)
        return Job, Machine, AGV

    def rule8(self):
        Job = self.job_4()
        Machine, AGV = self.machine_2(Job)
        return Job, Machine, AGV

    def rule9(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        Job_i = random.choice(UC_Job)
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for k in range(self.M_num):
            if self.Processing_time[Job_i][On][k] != -1:
                Mk.append(1)
            else:
                Mk.append(0)
        # 获取所有值为1的元素的索引
        ones_indices = [index for index, value in enumerate(Mk) if value == 1]
        Machine = random.choice(ones_indices)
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

    def last_op_time(self, i):
        try:
            last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
        except:
            last_ot = 0
        return last_ot

    # def reward(self):
    #     last_machine = max(self.CTK)
    #     r1 = 0
    #     r2 = 0
    #     time = []
    #     for i in range(self.J_num):
    #         if self.last_op_time(i) <= last_machine:
    #             r1 += (last_machine - self.last_op_time(i))
    #         else:
    #             r1 += 0
    #
    #         if self.J[i] > self.OP[i]:
    #             T_left = 0
    #             T_left_tran = 0
    #             for j in range(self.OP[i], self.J[i]):
    #                 M_ij = [k for k in self.Processing_time[i][j] if k > 0]
    #                 T_left += sum(M_ij) / len(M_ij)
    #                 # 剩余操作平均运输时间
    #                 available_machine_indices = find_valid_indices_in_3d(self.Processing_time)
    #                 trans_time_set = []
    #                 for h in available_machine_indices[i][j]:
    #                     for k in available_machine_indices[i][j - 1]:
    #                         tr = self.matrix_trans_time[k + 1][h + 1]
    #                         if tr != 0:
    #                             trans_time_set.append(tr)
    #                 T_left_tran += (sum(trans_time_set) / len(available_machine_indices[i][j - 1]))
    #             time.append(T_left + T_left_tran)
    #         else:
    #             time.append(0)
    #     for i in range(self.J_num):
    #         if self.D[i] >= (self.last_op_time(i) + time[i]):
    #             r2 += (self.D[i] - (self.last_op_time(i) + time[i]))
    #         else:
    #             r2 += 0
    #     return r1 + r2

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
            # machine_name = "Machine-{}".format(idx + 1)
            machine_name = "机器-{}".format(idx + 1)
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