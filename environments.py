from agent import Agent
from tesspy import Tessellation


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
    

class Tesselated_Square:
    def __init__(self):
        pass

    def reset():
        pass


class Wheel_Env:
    def __init__(self):
        pass
    def reset():
        pass
    



def test_environments():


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
