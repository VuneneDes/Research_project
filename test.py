import numpy as np
import gymnasium
import pettingzoo
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
import torch
import torch.nn as nn
from gymnasium.spaces import Discrete, Box
from environments import Square_Environment,Tesselated_Square,Wheel_Env
from tesspy import Tessellation





class ScalableMultiTopologyNuelEnv(AECEnv):

    def __init__(self,min_agents,max_agents,max_cycles=100):
        super().__init__()
        self.min_agents=min_agents
        self.max_agents=max_agents
        self.max_cycles = max_cycles 

        self.possible_agents = [f"agent_{i}" for i in range(max_agents)]  
        self.agents = list(self.possible_agents)

        self._action_spaces = {agent: Discrete(3) for agent in self.possible_agents}
        self._observation_spaces = {
            agent: Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self.topology = None

    def action_space(self, agent):
        return self._action_spaces[agent]

    def observation_space(self, agent):
        return self._observation_space[agent]

    def _clear_rewards(self):
        for agent in self.possible_agents:
            self.rewards[agent] = 0.0



    #Function that resets the environment for a new simulation episode or run.
    def reset(self, seed=None, options=None):

        if seed is not None:
            np.random.seed(seed)

        options = options or {}
        num_agents = options.get("num_agents", self.min_agents)
        self.topology = options.get("topology", "triangle").lower()    #Topology option choice 

        self.agents = self.possible_agents[:num_agents]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        self._cumulative_rewards = {agent: 0.0 for agent in self.possible_agents}
        self.rewards = {agent: 0.0 for agent in self.possible_agents}
        self.terminations = {agent: False for agent in self.possible_agents}
        self.truncations = {agent: False for agent in self.possible_agents}
        self.infos = {agent: {} for agent in self.possible_agents}

        self.p_i = {agent: 1.0 for agent in self.agents}
        self.status = {agent: True for agent in self.agents}
        self.history = {agent: [] for agent in self.agents}

        self.step_count = 0

        self.layout = {}
        if self.topology == "triangle":           #Toplogy option choice 
            self._build_triangle_layout(num_agents)
        else:
            self._build_square_layout(num_agents)

    

    #Returns the left and right opponent for each agent that is still
    def observe(self, agent):
        if agent not in self.agents:
            return np.zeros((4,), dtype=np.float32)

        left_id, right_id = self.layout.get(agent, (None, None))
        
        left_p = self.p_i[left_id] if left_id and self.status.get(left_id, False) else 0.0
        right_p = self.p_i[right_id] if right_id and self.status.get(right_id, False) else 0.0

        return np.array([
            float(self.status[agent]),
            self.p_i[agent],
            left_p,
            right_p
        ], dtype=np.float32)


    #function executes a single agent's turn in the simulation
    def step(self, action):
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            return self._was_dead_step(action)
             
        current_agent = self.agent_selection
        self._cumulative_rewards[current_agent] = 0.0
        self.step_count += 1

        target = None   
        if action is not None and self.status.get(current_agent, False):
            self.history[current_agent].append(action)
            left_neighbour, right_neighbour = self.layout[current_agent]
                
            if action == 1:
                target = left_neighbour
            elif action == 2:
                target = right_neighbour

            elif action == 0:
                self.rewards[current_agent] = -0.01

            if target and self.status.get(target, False):
                shot = np.random.random() < self.p_i[current_agent]
                if shot:
                    self.status[target] = False
                    self.terminations[target] = True
                    self.rewards[current_agent] = 1.0
                    if target in self.agents:
                        self.agents.remove(target)
                else:
                    self.p_i[current_agent] = max(0.1, self.p_i[current_agent] - 0.1)
                    self.rewards[current_agent] = -0.1

        active_agents = [a for a in self.possible_agents if self.status.get(a, False)]
        if len(active_agents) <= 1:
            for a in self.possible_agents:
                self.terminations[a] = True

        if self.step_count >= self.max_cycles * len(self.possible_agents):
            for a in self.possible_agents:
                self.truncations[a] = True

        if self._agent_selector.is_last():
            self._accumulate_rewards()
        else:
            self._clear_rewards()

        self.agent_selection = self._agent_selector.next()
        
    def _build_triangle_layout(self, num_agents):
        for i, agent in enumerate(self.agents):
            left = self.agents[(i - 1) % num_agents]
            right = self.agents[(i + 1) % num_agents]
            self.layout[agent] = (left, right)

    def _build_square_layout(self, num_agents):
        for i, agent in enumerate(self.agents):
            left = self.agents[(i - 1) % num_agents]
            right = self.agents[(i + 1) % num_agents]
            self.layout[agent] = (left, right)
                 
        
        



class Deep_Q_Network(nn.Module):
    def __init__(self,obs_dim=4,action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        ) 

    def forward(self, x):
        return self.net(x)

class Dynamic_Programming:
    def __init__(self,q_network):
        self.gamma=0.99
        self.q_network= q_network if q_network is not None else Deep_Q_Network()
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
    def __init__(self, num_agents=6, topology="triangle",max_cycles=100,epsilon=0.3):
        self.num_agents = num_agents
        self.topology = topology
        self.epsilon = epsilon

        self.env = ScalableMultiTopologyNuelEnv(
            min_agents=1,
            max_agents=num_agents
        )

        self.q_net = Deep_Q_Network()
        self.dp_analyzer = Dynamic_Programming(self.q_net)
        self.dp_history_logs = []

    def run(self):
        
        self.env.reset(options={"num_agents": self.num_agents, "topology": self.topology})

        for agent in self.env.agent_iter():
            observation, reward, terminal, trunc, add_info = self.env.last()
            action=None

            if terminal or trunc:
                action = None
            else:
                dp_analysis = self.dp_analyzer.compute_dominant_strategy(observation, agent)
                
                active_count = sum(1 for a in self.env.agents if self.env.status[a])
                dp_analysis["active_agents_count"] = active_count
                self.dp_history_logs.append(dp_analysis)

                print(f"[{agent}] Active: {active_count} | V(s): {dp_analysis['V_s']:.3f} | "
                      f"Q-Vals: {dp_analysis['q_values']} | Dominant Strategy: {dp_analysis['dominant_strategy']}")

                if np.random.rand() < self.epsilon:
                    action = self.env.action_space(agent).sample()
                else:
                    action = int(np.argmax(list(dp_analysis["q_values"].values())))

            self.env.step(action)


sim = simulation(num_agents=6, topology="triangle")
sim.run()