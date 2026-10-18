"""Uniform absolute eligibility, with bounded actual-deadline submission slots."""
import math


class FullKnowledgeSubmission:
    minimum_ratio=1.

    def __init__(self,identifier,team_size,width,height,resolution):
        self.identifier=identifier;self.team_size=max(1,team_size)
        self.total=math.ceil(width/resolution)*math.ceil(height/resolution)
        self.last={};self.attempted=False

    def decide(self,now,known,peers=(),requested=False,hard=False,urgent=False):
        eligible=known==self.total
        slot=(now//2)%self.team_size==self.identifier
        self.last=dict(step=int(now),known=int(known),total=self.total,known_ratio=known/self.total,
                       eligible=eligible,slot=slot,requested=bool(requested),hard=bool(hard))
        if self.attempted or not slot:return None
        if hard or urgent:reason='ordered actual deadline fallback'
        elif requested and eligible:reason='full knowledge autonomous submission'
        else:return None
        self.attempted=True
        return reason
