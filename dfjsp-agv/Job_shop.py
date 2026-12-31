import numpy as np
import random
from Object_for_FJSP import Object
from Instance_Generator import find_valid_indices_in_3d


def calculate_average(values):
    """计算平均值"""
    return np.mean(values)


def calculate_standard_deviation(values, mean):
    """计算标准差"""
    squared_diffs = np.square(values - mean)
    return np.sqrt(np.sum(squared_diffs) / len(values))


def calculate_load_ratio_and_std_dev(values, mean):
    """计算最大负载与平均负载的比值及负载的标准差与平均负载的比值"""
    load_max = np.max(values)
    load_std = calculate_standard_deviation(values, mean)
    load_avg_ratio = load_max / mean
    std_to_avg_ratio = load_std / mean
    return load_avg_ratio, std_to_avg_ratio


class Situation:#强化学习与之交互的环境，负责提取当前车间的特征，定义启发式规则动作，执行调度时间轴的推演前向插入逻辑，计算缩短迟到时间的奖励。
    def __init__(self, J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, Total_AGV):
        self.A = A  # 工件到达时间
        self.D = D  # 交货期
        self.O_num = O_num  # 工序总数
        self.M_num = M_num  # 机器数
        self.J_num = J_num  # 工件数
        self.J = J  # 工件对应的工序数
        self.Processing_time = Processing_time  # 加工时间
        self.matrix_trans_time = matrix_trans_time
        self.Job_DDT = Job_DDT
        self.AGV = Total_AGV

        # 画图数据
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
        self.makespan = self.c_max()

    def features(self):
        # ================Machine=====================
        u_ave_mac = calculate_average(self.UK)
        u_std_mac = calculate_standard_deviation(self.UK, u_ave_mac)

        load_ave_mac = calculate_average(self.use_time)
        lb_mac_ratio, lb_std_mac = calculate_load_ratio_and_std_dev(self.use_time, load_ave_mac)

        # =================AGV=========================
        u_ave_agv = calculate_average(self.UK_agv)
        u_std_agv = calculate_standard_deviation(self.UK_agv, u_ave_agv)

        load_ave_agv = calculate_average(self.use_time_agv)
        lb_agv_ratio, lb_std_agv = calculate_load_ratio_and_std_dev(self.use_time_agv, load_ave_agv)

        # =================Job=========================
        # 操作平均完成率
        OP_ave = sum(self.OP) / self.O_num
        # 作业平均完成率
        CRJ_ave = calculate_average(self.CRJ)
        # 估计迟到率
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
                # if self.Jobs.End[i] != [] and self.Jobs.End[-1] > self.D[i]:
                if self.Jobs[i].End and self.Jobs[i].End[-1] > self.D[i]:
                    n_tard += (self.J[i] - self.OP[i])
        try:
            Tard_a = n_tard / n_left
        except:
            Tard_a = 9999
        return np.array([u_ave_mac, u_std_mac, lb_mac_ratio, lb_std_mac]), np.array(
            [u_ave_agv, u_std_agv, lb_agv_ratio, lb_std_agv]), np.array([
            OP_ave, CRJ_ave, Tard_e, Tard_a])

    # 更新数据
    def _Update(self, Job, Machine, AGV):
        self.CTK[Machine] = max(self.Machines[Machine].End)
        self.OP[Job] += 1
        self.CRJ[Job] = self.OP[Job] / self.J[Job]

        self.UK[Machine] = sum(self.Machines[Machine].T) / self.CTK[Machine]
        self.use_time[Machine] = sum(self.Machines[Machine].T)

        self.CTK_agv[AGV] = max(self.Agv[AGV].End)
        self.UK_agv[AGV] = sum(self.Agv[AGV].T) / self.CTK_agv[AGV]
        self.use_time_agv[AGV] = sum(self.Agv[AGV].T)

        # if self.Jobs[Job].assign_for and self.Jobs[Job].assign_for[-1] != Machine:
        #     self.location[AGV] = Machine
        self.location[AGV] = Machine

    # def scheduling(self, job_i, mac_i, agv_i):
    #     O_n = len(self.Jobs[job_i].End)  # 当前作业对应的操作
    #     try:
    #         last_ot = max(self.Jobs[job_i].End)  # 上道工序加工时间
    #     except:
    #         last_ot = 0
    #     try:
    #         last_mt = max(self.Machines[mac_i].End)  # 机器最后完工时间
    #     except:
    #         last_mt = 0
    #     try:
    #         last_at = max(self.Agv[agv_i].End)  # AGV最后完工时间
    #     except:
    #         last_at = 0
    #
    #     empty_time, load_time = 0, 0
    #     location_now = self.location[agv_i]
    #     if location_now == -1:
    #         load_time = self.matrix_trans_time[0][mac_i + 1]
    #     else:
    #         if self.Jobs[job_i].assign_for:
    #             Machine_last = self.Jobs[job_i].assign_for[-1]
    #             empty_time = self.matrix_trans_time[location_now + 1][Machine_last + 1]
    #             load_time = self.matrix_trans_time[Machine_last + 1][mac_i + 1]
    #         else:
    #             empty_time = self.matrix_trans_time[location_now + 1][0]
    #             load_time = self.matrix_trans_time[0][mac_i + 1]
    #     trans_time = empty_time + load_time
    #
    #     if load_time != 0:
    #         if self.Jobs[job_i].End:  # 判断是否第一个操作
    #             self.Agv[agv_i]._add(max(last_ot, last_at), trans_time + max(last_ot, last_at), job_i, trans_time)
    #             self.order_agv_start.append(max(last_ot, last_at))
    #             self.order_agv_PT.append(trans_time)
    #             self.order_agv.append(agv_i)
    #             self.order_job_agv.append(job_i)
    #         else:
    #             a = max(last_ot, last_at)
    #             if self.A[job_i] >= a:
    #                 start_trans = self.A[job_i]
    #             else:
    #                 start_trans = a
    #             self.Agv[agv_i]._add(start_trans, trans_time + start_trans, job_i, trans_time)
    #             self.order_agv_start.append(start_trans)
    #             self.order_agv_PT.append(trans_time)
    #             self.order_agv.append(agv_i)
    #             self.order_job_agv.append(job_i)
    #         Start_time = max(last_mt, max(self.Agv[agv_i].End))
    #     else:
    #         Start_time = last_mt
    #
    #     PT = self.Processing_time[job_i][O_n][mac_i]  # 工序加工时间
    #     end_time = Start_time + PT
    #
    #     self.Machines[mac_i]._add(Start_time, end_time, job_i, PT)
    #     self.Jobs[job_i]._add(Start_time, end_time, mac_i, PT)
    #
    #     self.order_job.append(job_i)
    #     self.order_machine.append(mac_i)
    #     self.order_start.append(Start_time)
    #     self.order_PT.append(PT)
    #
    #     self._Update(job_i, mac_i, agv_i)

    def scheduling(self, job_i, mac_i, agv_i):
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

        PT = self.Processing_time[job_i][O_n][mac_i]  # 工序加工时间
        Start_time = 0

        # 找到机器空闲时间
        machine_idle_time = self.Machines[mac_i].idle_time()
        # 找到AGV空闲时间
        agv_idle_time = self.Agv[agv_i].idle_time()
        if len(machine_idle_time) != 0 and len(agv_idle_time) == 0:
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
                for i in range(len(machine_idle_time)):
                    if machine_idle_time[i][0] >= max(self.Agv[agv_i].End):
                        if machine_idle_time[i][1] - machine_idle_time[i][0] >= PT:
                            if machine_idle_time[i][0] > last_ot:
                                Start_time = machine_idle_time[i][0]
                            if machine_idle_time[i][0] < last_ot and machine_idle_time[i][1] - last_ot >= PT:
                                Start_time = last_ot
                    else:
                        if machine_idle_time[i][1] - max(self.Agv[agv_i].End) >= PT:
                            Start_time = max(self.Agv[agv_i].End)
            else:
                Start_time = last_mt
                for i in range(len(machine_idle_time)):
                    if machine_idle_time[i][1] - machine_idle_time[i][0] >= PT:
                        if machine_idle_time[i][0] > last_ot:
                            Start_time = machine_idle_time[i][0]
                        if machine_idle_time[i][0] < last_ot and machine_idle_time[i][1] - last_ot >= PT:
                            Start_time = last_ot


        elif len(machine_idle_time) == 0 and len(agv_idle_time) != 0:
            if load_time != 0:
                if self.Jobs[job_i].End:  # 判断是否第一个操作
                    start_trans = max(last_ot, last_at)
                    for i in range(len(agv_idle_time)):
                        if agv_idle_time[i][1] - agv_idle_time[i][0] >= trans_time:
                            if agv_idle_time[i][0] >= last_ot:
                                start_trans = agv_idle_time[i][0]
                            if agv_idle_time[i][0] < last_ot and agv_idle_time[i][1] - last_ot >= trans_time:
                                start_trans = last_ot
                    self.Agv[agv_i]._add(start_trans, trans_time + start_trans, job_i, trans_time)
                    self.order_agv_start.append(start_trans)
                    self.order_agv_PT.append(trans_time)
                    self.order_agv.append(agv_i)
                    self.order_job_agv.append(job_i)
                else:
                    a = max(last_ot, last_at)
                    if self.A[job_i] >= a:
                        start_trans = self.A[job_i]
                    else:
                        start_trans = a
                    for i in range(len(agv_idle_time)):
                        if agv_idle_time[i][1] - agv_idle_time[i][0] >= trans_time:
                            if agv_idle_time[i][0] >= self.A[job_i]:
                                start_trans = agv_idle_time[i][0]
                            if agv_idle_time[i][0] < self.A[job_i] and agv_idle_time[i][1] - self.A[
                                job_i] >= trans_time:
                                start_trans = self.A[job_i]
                    self.Agv[agv_i]._add(start_trans, trans_time + start_trans, job_i, trans_time)
                    self.order_agv_start.append(start_trans)
                    self.order_agv_PT.append(trans_time)
                    self.order_agv.append(agv_i)
                    self.order_job_agv.append(job_i)
                Start_time = max(last_mt, trans_time + start_trans)
            else:
                Start_time = last_mt
        else:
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

        end_time = Start_time + PT

        self.Machines[mac_i]._add(Start_time, end_time, job_i, PT)
        self.Jobs[job_i]._add(Start_time, end_time, mac_i, PT)

        self.order_job.append(job_i)
        self.order_machine.append(mac_i)
        self.order_start.append(Start_time)
        self.order_PT.append(PT)

        self._Update(job_i, mac_i, agv_i)

    # def reward(self):
    #     # 延迟
    #     Mt_now = self.MT()
    #     rt1 = self.MT_last - Mt_now
    #     self.MT_last = Mt_now
    #
    #     # 完工时间
    #     Cmax = self.c_max()
    #     rt2 = self.makespan - Cmax
    #     self.makespan = Cmax
    #     return 0.5 * rt1 + rt2 * 0.5

    def reward(self):
        # 延迟
        Mt_now = self.MT()
        rt1 = self.MT_last - Mt_now
        self.MT_last = Mt_now
        return rt1

    # def reward(self):
    #     # 完工时间
    #     Cmax = self.c_max()
    #     rt2 = self.makespan - Cmax
    #     self.makespan = Cmax
    #     return rt2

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
        return max(makespan)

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
            T_ijave.append((T_cur + sum(Tad) + sum(Tad_tran) - self.D[i]) * (self.Job_DDT[i]))
        Job_i = Tard_Job[np.argmax(T_ijave)]
        return Job_i

    def last_op_time(self, i):
        try:
            last_ot = max(self.Jobs[i].End)  # 上道工序加工时间
        except:
            last_ot = 0
        return last_ot

    def job_rule1(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        Tard_Job = [i for i in range(self.J_num) if
                    self.OP[i] < self.J[i] and self.D[i] < max(T_cur, self.last_op_time(i))]
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        if Tard_Job == []:
            Job_i = UC_Job[
                np.argmin(
                    [(self.D[i] - max(T_cur, self.last_op_time(i))) / ((self.J[i] - self.OP[i]) * self.Job_DDT[i]) for i
                     in UC_Job]
                )
            ]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        return Job_i

    def job_rule2(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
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
                    [(self.D[i] - max(T_cur, self.last_op_time(i))) / (T_ijave[UC_Job.index(i)] * self.Job_DDT[i]) for i
                     in UC_Job]
                )
            ]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        return Job_i

    def job_rule3(self):
        # T_cur:平均完工时间
        T_cur = sum(self.CTK) / self.M_num
        Tard_Job = [i for i in range(self.J_num) if
                    self.OP[i] < self.J[i] and self.D[i] < max(T_cur, self.last_op_time(i))]
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        if Tard_Job == []:
            Job_i = UC_Job[np.argmin(
                [self.CRJ[i] * (self.D[i] - max(T_cur, self.last_op_time(i))) / self.Job_DDT[i] for i in UC_Job])]
        else:
            if len(Tard_Job) == 1:
                Job_i = Tard_Job[0]
            else:
                Job_i = self.remain_time(T_cur, Tard_Job, self.OP, self.J)
        return Job_i

    def job_rule4(self):
        UC_Job = [j for j in range(self.J_num) if self.OP[j] < self.J[j]]
        Job_i = random.choice(UC_Job)
        return Job_i


    def machine_rule1(self, Job_i):
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for k in range(self.M_num):
            if self.Processing_time[Job_i][On][k] != -1:
                Mk.append(self.CTK[k])
            else:
                Mk.append(99999)
        Machine = np.argmin(Mk)
        return Machine

    def machine_rule2(self, Job_i):
        On = len(self.Jobs[Job_i].End)
        Mk = []
        for k in range(self.M_num):
            if self.Processing_time[Job_i][On][k] != -1:
                Mk.append(self.Processing_time[Job_i][On][k])
            else:
                Mk.append(99999)
        Machine = np.argmin(Mk)
        return Machine

    def machine_rule3(self, Job_i):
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
                available_machine.append(self.UK[i])

        Machine = np.argmin(available_machine)
        return Machine

    def machine_rule4(self, Job_i):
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
        return Machine

    def machine_rule5(self, Job_i):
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
        return Machine

    def agv_rule1(self, Job_i, Machine):
        AGV = np.argmin(self.CTK_agv)
        return AGV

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

    def agv_rule3(self):
        AGV = np.argmin(self.UK_agv)
        return AGV

    def agv_rule4(self):
        AGV = np.argmin(self.use_time_agv)
        return AGV

    def agv_rule5(self):
        return random.randint(0, self.AGV - 1)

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
