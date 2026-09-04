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
        alive_opponents = self.get_active_opponents()
                
        if not alive_opponents:
            return None 
    
        alive_opponents.sort(key=lambda x: x.marksmanship, reverse=True)
       
        sorted_opponents = sorted(alive_opponents, key=lambda opp: opp.marksmanship, reverse=True)

        if self.marksmanship >= self.threshold:
            return sorted_opponents[0]
        else:
           return sorted_opponents[-1]


