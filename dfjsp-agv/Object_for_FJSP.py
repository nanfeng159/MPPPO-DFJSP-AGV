class Object:
    def __init__(self, I):
        self.I = I
        self.Start = []
        self.End = []
        self.T = []
        self.assign_for = []

    def _add(self, Start, End, obs, pt):  # 机器Start_time,end_time,Job,PT  作业 Start_time,end_time,Machine,PT
        self.Start.append(Start)
        self.End.append(End)
        self.Start.sort()
        self.End.sort()
        self.T.append(pt)
        self.assign_for.insert(self.End.index(End), obs)

    # 局部搜索
    def idle_time(self):
        Idle = []
        try:
            if self.Start[0] != 0:
                Idle.append([0, self.Start[0]])
            K = [[self.End[i], self.Start[i]]
                 for i in range(len(self.End)) if self.Start[i + 1] - self.End[i] >= 0]
            Idle.extend(K)
        except:
            pass
        return Idle
