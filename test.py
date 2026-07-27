import numpy as np
import gymnasium
import torch.nn as nn
from gymnasium.spaces import Discrete, Box
from pettingzoo import AECEnv
from pettingzoo.utils import agent_selector
from scalable_nuel_env import ScalableCircularNuelEnv



class Deep_Q_Network:
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

class Dynamic_Programming:
    def __init__(self):
        self.gamma=0.99
        self.q_network= Deep_Q_Network()
        self.action_names = {0: "Abstain", 1: "Target Left", 2: "Target Right"}

    def compute_dominant_strategy(self,observation,agent):   #[status,pos,right_pos,left_pos]
        obs_tensor=torch.FloatTensor(observation).unsqueeze(0)

        with torch.no_grad():
            q_values=self.q_network(obs_tensor).squeeze(0).numpy()

        state_V_s=np.max(q_values)
        current_policy=np.argmax(q_values)
        dominant_strategy=self.action_names[current_policy]

        return {
            "agent": agent,
            "V_s": float(state_V_s),
            "q_values": {self.action_names[i]: float(q_values[i]) for i in range(3)},
            "dominant_strategy": dominant_strategy
        }
    

class simulation(num_agents):
    env = ScalableCircularNuelEnv(min_agents=5, max_agents=10)
    q_net = Deep_Q_Network()
    dp_analyzer = Dynamic_Programming(q_network=q_net)

    env.reset(options={"num_agents": num_agents})
   
    
    dp_history_logs = []

    for agent in env.agent_iter():
        observation, reward, terminal, trunc, add_info = env.last()

        if terminal or trunc:
            action = None
        else:
            dp_analysis = dp_analyzer.evaluate_state(agent, observation)
            



            
            # Record state observations & active count for strategy shift tracking
            active_count = sum(1 for a in env.agents if env.status[a])
            dp_analysis["active_agents_count"] = active_count
            dp_history_logs.append(dp_analysis)

            # Print DP observation in real time
            print(f"[{agent}] Active: {active_count} | V(s): {dp_analysis['V_s']:.3f} | "
                  f"Q-Vals: {dp_analysis['q_values']} | Dominant Strategy: {dp_analysis['dominant_strategy']}")

            # Step B: Select action (Epsilon-greedy or DP optimal action)
            action = np.argmax(list(dp_analysis["q_values"].values()))

        env.step(action)

    print("\n=== Simulation Complete ===")
    return dp_history_logs
