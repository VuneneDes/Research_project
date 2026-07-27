import torch 
import pettingzoo as pz
import math
import torch.nn as nn





#0.5 chosen as threshold todetermine wheter or not the agent target thes weaker or stronger opponent.An agents behaviour in a n person
# duel, where the agent only interacts with the opposing players adjacent to them, the agent would have to choose straegy basd on their marksmanship and history

class Agent:
    def __init__(self, agent_id,threshold=0.5):
        self.agent_id = agent_id
        self.marksmanship = 1.0  
        self.status = True    
        self.opponents = [] 
        self.history = []  
        self.threshold = threshold 
    

    def get_active_opponents(self, opponents_list):
        self.opponents = opponents_list
        return [opp for opp in self.opponents if opp.status]

    def eliminated(self):
        self.status = False

    def shot_miss(self):
        if self.status:
            self.marksmanship = max(0.1, self.marksmanship - 0.1)
    
    def target_opponent(self):
        if not self.status:
            return None
            
        target = self.strategy_profile()
        
        if target:
            self.history.append(f"Targeted {target.agent_id}")
        else:
            self.history.append("No target")
            
        return target
    
    def strategy_profile(self):
        alive_opponents = self.get_alive_opponents()
                
        if not alive_opponents:
            return None 
    
        alive_opponents.sort(key=lambda x: x.marksmanship, reverse=True)
       
        sorted_opponents = sorted(alive_opponents, key=lambda opp: opp.marksmanship, reverse=True)

        if self.marksmanship >= self.threshold:
            return sorted_opponents[0]
        else:
           return sorted_opponents[-1]


class Triangle_Environment:
    def __init__(self, agent_num):
        self.agents = [Agent(agent_id=a) for a in range(agent_num)]
        self.layout = {}
        self.triangle_build(agent_num)

    def triangle_build(self, agent_num):
        rows = []
        current_id = 0
        row_size = 1
        
        while current_id < agent_num:
            row = list(range(current_id, min(current_id + row_size, agent_num)))
            rows.append(row)
            current_id += row_size
            row_size += 1


        for row_index, current_row in enumerate(rows):
            for pos_index, agent_id in enumerate(current_row):
                left_opponent = agent_id
                right_opponent = agent_id

                if row_index == 0:
                     left_opponent = rows[1][0]
                     right_opponent = rows[1][-1]
                
                else:
                    if pos_index > 0:
                        left_opponent = current_row[pos_index - 1]
                    else:
                        left_opponent = rows[row_index - 1][0]

                    if pos_index < len(current_row) - 1:
                        right_opponent = current_row[pos_index + 1]
                    else:
                        right_opponent = rows[row_index - 1][-1]

                self.layout[agent_id] = (left_opponent, right_opponent)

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
    
class Square_Environment:
    def __init__(self, agent_num):
        self.agents = [Agent(agent_id=a) for a in range(agent_num)]
        self.layout = {}
        self.square_build(agent_num)

    def square_build(self, agent_num):
        
        if agent_num in [4, 6, 8, 10]:
            cols = 2
        else:
            cols = 3

        rows = []
        current_id = 0
      
        while current_id < agent_num:
            row = list(range(current_id, min(current_id + cols, agent_num)))
            rows.append(row)
            current_id += cols

        num_rows = len(rows)

        for r_idx, row in enumerate(rows):
            row_len = len(row)
            for c_idx, agent_id in enumerate(row):

                if c_idx==0:
                    
                    right_opponent=row[1] if row_len>1 else agent_id
                    next_row=(r_idx +1) % num_rows
                    left_opponent=rows[next_row][0]


                elif c_idx==(cols-1):
                    left_opponent=row[c_idx -1]
                    next_r= (r_idx +1)% num_rows
                    right_col= min(c_idx,len(rows[next_r]) - 1)
                    right_opponent=rows[next_r][right_col]

                else:
                    left_opponent=row[c_idx - 1]
                    right_opponent=row[c_idx + 1]


                self.layout[agent_id] = (left_opponent, right_opponent)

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
    

def test_environments():

    print("Testing Triangle Environment with varying number of agents...\n")
    for run in range(5, 11): 
        print(f"\n=========================================")
        print(f" Triangle: N = {run}")
        print(f"=========================================")
        
        env = Triangle_Environment(run)

        print("---Neighbors ---")
        for i in range(run):
            neighbors = env.get_neighbours(i)
            if neighbors[0] is not None: 
                _, left, right = neighbors
                print(f"  Agent {i} -> Left Opponent: Agent {left.agent_id}, Right Opponent: Agent {right.agent_id}")



    print("\n\nTesting Square Environment with specific agent counts...\n")
    square_runs = [4, 6, 8, 9, 10]
    
    for run in square_runs: 
        print(f"\n=========================================")
        print(f" Square: N = {run}")
        print(f"=========================================")
        
        env = Square_Environment(run)

        print("--- Neighbors ---")
        for i in range(run):
            neighbors = env.get_neighbours(i)
            if neighbors and neighbors[0] is not None: 
                _, left, right = neighbors
                print(f"  Agent {i} -> Left Opponent: Agent {left.agent_id}, Right Opponent: Agent {right.agent_id}")


class Simulation:
    def __init__(self):
        pass
