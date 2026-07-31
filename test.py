import numpy as np
import gymnasium
import pettingzoo
from pettingzoo import AECEnv
import torch.nn as nn
from gymnasium.spaces import Discrete, Box


class ScalableMultiTopologyNuelEnv(AECEnv):

    def __init__(self,min_agents,max_agents):
        super().__init__()
        self.min_agents=min_agents
        self.max_agents=max_agents

        self.available_agents=max_agents  

        self.action_spaces = {agent: Discrete(3) for agent in self.possible_agents}

        self.observation_space ={
            agent: Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
            for agent in self.available_agents
        }
        self.topology=None

        
    def reset(self,topology,seed=None, options=None,):

        if seed is not None:
            np.random.seed(seed)

        options=options
        num_agents= options.get(self.min_agents)
        self.topology=options.get(topology).lower()

        


        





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
    

class simulation:
    def __init__(self,num_agents):
        self.num_agents=num_agents

    env = ScalableCircularNuelEnv(min_agents=5, max_agents=10)
    q_net = Deep_Q_Network()
    dp_analyzer = Dynamic_Programming(q_network=q_net)

    #env.reset(options={f"num_agents", {num_agents}})
   
    
    dp_history_logs = []

    for agent in env.agent_iter():
        observation, reward, terminal, trunc, add_info = env.last()

        if terminal or trunc:
            action = None
        else:
            dp_analysis = dp_analyzer.evaluate_state(agent, observation)
            
            active_count = sum(1 for a in env.agents if env.status[a])
            dp_analysis["active_agents_count"] = active_count
            dp_history_logs.append(dp_analysis)

            
            print(f"[{agent}] Active: {active_count} | V(s): {dp_analysis['V_s']:.3f} | "
                  f"Q-Vals: {dp_analysis['q_values']} | Dominant Strategy: {dp_analysis['dominant_strategy']}")

        
            action = np.argmax(list(dp_analysis["q_values"].values()))

        env.step(action)

    