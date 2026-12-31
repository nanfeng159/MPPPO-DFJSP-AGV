import random

from public_ppo import PPO
import time
import numpy as np
import pandas as pd
import torch
from Instance_Generator import instance_generator
from Lu_DDQN.lu_Job_shop import Situation


def save_params(actor_net, critic_net):
    torch.save(actor_net.state_dict(), r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Lu_DDQN\param/actor_net.model')
    torch.save(critic_net.state_dict(), r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Lu_DDQN\param/critic_net.model')


def load_params(actor_net, critic_net):
    critic_net.load_state_dict(torch.load(r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Lu_DDQN\param/critic_net.model'))
    actor_net.load_state_dict(torch.load(r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Lu_DDQN\param/actor_net.model'))
    return actor_net, critic_net


device = torch.device('cuda') if torch.cuda.is_available() \
    else torch.device('cpu')


def mian():
    Processing_time, A, D, M_num, Op_num, J, O_num, J_num, matrix_trans_time, Job_DDT, total_AGV, New_insert, E_ave = instance_generator(
        M_num=10, Total_AGV=5, New_insert=20, E_ave=200,
        reload_filename=r'C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\data/E_ave50/30_10_5.npy')  # 每次训练要改参数,M_num,New_insert,E_ave
    U = [random.choice(range(2)) for i in range(J_num)]

    selection_rule_agent = PPO(n_states=8, n_actions=9, memory_size=9, batch_size=2 * O_num, clip_ep=0.2,
                               O_num=O_num, new_insert=New_insert, e_ave=E_ave, m_num=M_num, device=device)

    column = ["episode", "mean_tard", "reward", "min_mean_tard"]
    results = pd.DataFrame(columns=column, dtype=float)
    index = 0
    converged = 0
    min_tard = 100000
    converged_value = []

    t0 = time.time()
    for i_epoch in range(9000):
        if time.time() - t0 >= 14400:
        # if time.time() - t0 >= 15:
            break
        bs, ba, br, bp = [], [], [], []
        for m in range(selection_rule_agent.memory_size):  # memory size is the number of complete episode
            Sit = Situation(J_num, M_num, O_num, J, Processing_time, D, A, matrix_trans_time, Job_DDT, total_AGV, U)
            buffer_s, buffer_a, buffer_r, buffer_p = [], [], [], []
            episode_reward = 0

            obs_job_last_t = np.zeros(8)
            done = False
            for i in range(O_num):
                at, action_prob = selection_rule_agent.select_action(obs_job_last_t)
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
                r_t = Sit.reward()
                buffer_s.append(obs_job_last_t)
                buffer_a.append(at)
                buffer_r.append(r_t)
                buffer_p.append(action_prob)

                episode_reward += r_t

                # 状态更新
                obs_job_last_t = np.array(obs_t)

                if i == O_num - 1:
                    done = True
                if done:
                    v_s_ = 0
                    discounted_r_job = []
                    for r in buffer_r[::-1]:
                        v_s_ = r + selection_rule_agent.gamma * v_s_
                        discounted_r_job.append(v_s_)
                    discounted_r_job.reverse()
                    bs[len(bs):len(bs)] = buffer_s
                    ba[len(ba):len(ba)] = buffer_a
                    br[len(br):len(br)] = discounted_r_job
                    bp[len(bp):len(bp)] = buffer_p

                    index = i_epoch * selection_rule_agent.memory_size + m
                    total_tadiness = 0
                    Job = Sit.Jobs
                    End = []
                    for Ji in range(len(Job)):
                        End.append(max(Job[Ji].End))
                        if max(Job[Ji].End) > D[Ji]:
                            total_tadiness += (abs(max(Job[Ji].End) - D[Ji]))
                    mean_total_tardiness = total_tadiness / J_num
                    if min_tard > mean_total_tardiness:
                        min_tard = mean_total_tardiness

                    print('{}    {}    {:.2f}  {}'.format(i_epoch, mean_total_tardiness, episode_reward, min_tard))

                    results.loc[index] = [i_epoch, mean_total_tardiness, episode_reward, min_tard]
                    converged_value.append(mean_total_tardiness)
                    if len(converged_value) >= 31:
                        converged_value.pop(0)
                    break
        selection_rule_agent.update(bs, ba, br, bp)
        converged = index
        if min(converged_value) == max(converged_value) and len(converged_value) >= 30:
            converged = index
            break
        results.to_csv(r"C:\Users\建茹\Desktop\曲相关文件\资料整理\资料整理\论文源代码\第二篇\dfjsp-agv\Lu_DDQN\train_data\train_result.csv")
        save_params(selection_rule_agent.actor_net, selection_rule_agent.critic_net)


# mian()
