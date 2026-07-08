class Agent:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.marksmanship = 1.0  
        self.status = True       
    
    def eliminated(self):
        self.status = False

    def shot_miss(self):
        if self.status:
            self.marksmanship = max(0.1, self.marksmanship - 0.1)


class Triangle_Environment:
    def __init__(self,agent_num):
        self.agents = [Agent(agent_id=a) for a in range(agent_num)]

    def get_neighbours(self, current_index):
        if not self.agents[current_index].status:
            return None, None,None
        
        active_agents = [agent for agent in self.agents if (agent.status==True)]
        num_agents=len(active_agents)

        if num_agents <= 1:
            return None, None,None
 
        current_agent_index = active_agents.index(self.agents[current_index])

        right_idx = (current_agent_index + 1) % num_agents
        left_idx = (current_agent_index - 1) % num_agents

        right_neighbour = active_agents[right_idx]
        left_neighbour = active_agents[left_idx]

        return current_agent_index,left_neighbour,right_neighbour
    


def test_environments():
    for run in range(5,11):
        env = Triangle_Environment(run)
        
        
        


test_environments()
