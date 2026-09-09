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
import random
from collections import deque,namedtuple
from agent import Agent 
from environments import Square_Environment, Tesselated_Square, Wheel_Env


Experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])




class NuelEnv(AECEnv):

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
        self.topo_env = None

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


        if self.topology == "square":
            self.topo_env = Square_Environment(agent_num=num_agents)
            self.link_layout(num_agents)
        elif self.topology == "tesselated_square":
            self.topo_env = Tesselated_Square(agent_num=num_agents)
            self.link_layout(num_agents)
        elif self.topology == "wheel":
            self.topo_env = Wheel_Env()
            self.link_layout(num_agents)
        


    def link_layout(self, num_agents):
        for i in range(num_agents):
            agent_key = f"agent_{i}"
            _, left_obj, right_obj = self.topo_env.get_neighbours(i)
            
            left_key = f"agent_{left_obj.agent_id}" if left_obj else None
            right_key = f"agent_{right_obj.agent_id}" if right_obj else None
            
            self.layout[agent_key] = (left_key, right_key)
    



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
        

                 

#SharedReplayBuffer for all agents

class ReplayBuffer:
    def __init__(self, capacity, batch_size, seed=None):
        self.memory = deque(maxlen=capacity)
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        

    def add_to_history(self, state, action, reward, next_state, done):
        e = Experience(state, action, reward, next_state, done)
        self.memory.append(e)

    def sample_from_history(self):
    
        if len(self.memory) < self.batch_size:
            raise ValueError("Not enough samples")
        
        experiences = self.rng.sample(self.memory, self.batch_size)

        states = torch.tensor(np.array([e.state for e in experiences]), dtype=torch.float32)
        actions = torch.tensor(np.array([e.action for e in experiences]), dtype=torch.long)
        rewards = torch.tensor(np.array([e.reward for e in experiences]), dtype=torch.float32)
        next_states = torch.tensor(np.array([e.next_state for e in experiences]), dtype=torch.float32)
        dones = torch.tensor(np.array([e.done for e in experiences], dtype=np.uint8), dtype=torch.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)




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
        self.gamma=0.95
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
    def __init__(self, num_agents, topology="triangle",max_cycles=1000,epsilon=0.1,batch_size=32):
        self.num_agents = num_agents
        self.topology = topology
        self.epsilon = epsilon
        self.batch_size = batch_size

        self.env = NuelEnv(
            min_agents=1,
            max_agents=num_agents,
        )

        self.q_net = Deep_Q_Network()
        self.dp_analyzer = Dynamic_Programming(self.q_net)
        self.shared_buffer = ReplayBuffer(capacity=20000, batch_size=self.batch_size)

    def run(self,episodes=5):
        for ep in range(episodes):
            print(f"\n--- Starting Episode {ep + 1} ---")
            self.env.reset(options={"num_agents": self.num_agents, "topology": self.topology})

            last_obs = {}
            last_action = {}
            step_num = 0

            for agent in self.env.agent_iter():
                obs, reward, terminal, trunc, _ = self.env.last()
                done = terminal or trunc
                action = None

                if agent in last_obs and agent in last_action:
                    self.shared_buffer.add_to_history(
                        state=last_obs[agent],
                        action=last_action[agent],
                        reward=reward,
                        next_state=obs,
                        done=float(done)
                    )

                if done:
                    action = None
                else:
                    dp_analysis = self.dp_analyzer.compute_dominant_strategy(obs, agent)

                    if np.random.rand() < self.epsilon:
                        action = self.env.action_space(agent).sample()
                    else:
                        action = int(np.argmax(list(dp_analysis["q_values"].values())))

                    last_obs[agent] = obs
                    last_action[agent] = action

                    print(f"Step {step_num} | {agent} chosen action: {dp_analysis['dominant_strategy']} | Reward: {reward}")

                self.env.step(action)
                step_num += 1

                if len(self.shared_buffer) >= self.batch_size:
                    states, actions, rewards, next_states, dones = self.shared_buffer.sample_from_history()
                    print(f"[Buffer Update] Sampled mini-batch of size {self.batch_size} (Buffer total: {len(self.shared_buffer)})")

            print(f"Episode {ep + 1} finished. Remaining active agents: {len(self.env.agents)}")

    


sim = simulation(num_agents=4, topology="square")
sim.run()