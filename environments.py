from agent import Agent
from tesspy import Tessellation
import numpy as np
import math


class Square_Environment:
    def __init__(self, agent_num):
        self.agents = [Agent(agent_id=a) for a in range(agent_num)]
        self.layout = {}
        self.square_build(agent_num)

    def square_build(self, agent_num=4):
        cols = math.ceil(math.sqrt(agent_num))
        rows = math.ceil(agent_num / cols)
        
        grid = {}
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx < agent_num:
                    grid[(r, c)] = idx
                    idx += 1
        
        for (r, c), agent_id in grid.items():
            h_col = (c + 1) % cols
            while (r, h_col) not in grid:
                h_col = (h_col + 1) % cols
            left_id = grid[(r, h_col)]
        
            v_row = (r + 1) % rows
            while (v_row, c) not in grid:
                v_row = (v_row + 1) % rows
            right_id = grid[(v_row, c)]
        
            if right_id == agent_id:
                opposite_col = (c - 1) % cols
                right_id = grid[(r, opposite_col)]
        
            self.layout[agent_id] = (left_id, right_id) 

        

    def get_neighbours(self, current_index):
        if not self.agents[current_index].status:
            return None, None, None
        
        active_agents = [agent for agent in self.agents if agent.status]
        num_agents = len(active_agents)

        if num_agents <= 1:
            return None, None, None

        current_agent_index = active_agents.index(self.agents[current_index])

        left_id, right_id = self.layout[current_index]

        left_neighbour = self._find_active_opponents(current_index, left_id)
        right_neighbour = self._find_active_opponents(current_index, right_id)

        return current_agent_index, left_neighbour, right_neighbour

    def _find_active_opponents(self, shooter_id, initial_target_id):
        target = self.agents[initial_target_id]
        if target.status:
            return target

        for offset in range(1, len(self.agents)):
            check_id = (initial_target_id + offset) % len(self.agents)
            if self.agents[check_id].status and check_id != shooter_id:
                return self.agents[check_id]
            
        return None
    

class Tesselated_Square:

    def __init__(self, agent_num):
        self.agent_num = agent_num
        self.grid_size = math.ceil(math.sqrt(agent_num))
        self.agents = [Agent(agent_id=a) for a in range(agent_num)]
        self.pos = {}
        self.reset()

    def reset(self):
        coords = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)]
        np.random.shuffle(coords)

        for i, agent in enumerate(self.agents):
            agent.status = True
            agent.marksmanship = 1.0
            self.pos[agent.agent_id] = coords[i]


    def get_position(self, agent_id):
        if self.grid_size <= 1:
            return 0, 0
        x, y = self.pos[agent_id]
        return float(x / (self.grid_size - 1)), float(y / (self.grid_size - 1))

    def get_neighbours(self, current_index):
        shooter = self.agents[current_index]
        if not shooter.status:
            return None, None,None

        active_opponents = [a for a in self.agents if a.status and a.agent_id != current_index]
        if not active_opponents:
            return None, None,None

        shooter_pos = np.array(self.pos[current_index])
        def distance_to_shooter(opp):
            opp_pos = np.array(self.pos[opp.agent_id])
            return np.linalg.norm(shooter_pos - opp_pos)

        sorted_opponents = sorted(active_opponents, key=distance_to_shooter)

        left_target = sorted_opponents[0]
        right_target = sorted_opponents[1] if len(sorted_opponents) > 1 else sorted_opponents[0]

        return current_index,left_target, right_target


class Wheel_Env:
    def __init__(self):
        pass
    def reset():
        pass
    



def test_environments():
   
    
    print("\n--- Testing Square Environment ---")
    sq_env = Square_Environment(agent_num=4)
    for i in range(4):
        _, left, right = sq_env.get_neighbours(i)
        print(f"Agent {i}  Left Target: Agent {left.agent_id}, Right Target: Agent {right.agent_id}")

    print("Testing Tesellated square environment")
    agent_num_list=[4,8,12]
    
    
    for i in agent_num_list:
        tess_env=Tesselated_Square(i)
        print(f"Tesselate square with {i} agents ")
        for l in range(i):
         idx,left,right= tess_env.get_neighbours(l)
         print(f"Agent {l}  Left Target: Agent {left.agent_id}, Right Target: Agent {right.agent_id}")



#test_environments()