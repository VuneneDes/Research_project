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
    
    



class Square_Environment:
    def __init__(self):
        pass