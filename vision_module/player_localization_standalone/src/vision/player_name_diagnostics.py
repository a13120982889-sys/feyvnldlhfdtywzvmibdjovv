"""Bounded per-frame evidence, never shared with asynchronous searches."""
from collections import Counter
import math
import numpy as np


class NameplateDiagnostics:
    def __init__(self, limit=24):
        self.limit=limit
        self.counts=Counter()
        self.events=[]
        self.continuity={}
        self.dropped=0
        self.latest_candidate=None
        self.selected=None

    def note(self, stage, reason, **evidence):
        self.counts[reason]+=1
        full=len(self.events)>=self.limit
        continuation = stage == 'feature' and reason.startswith('feature_continuity_')
        if full:
            self.dropped+=1
            if stage not in ('verification','selection') and not continuation:return
        def safe(value):
            if isinstance(value,np.generic):value=value.item()
            if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [safe(v) for v in value]
            if isinstance(value,float) and not math.isfinite(value):return None
            return value
        event=dict(stage=stage,reason=reason,**safe(evidence))
        if stage=='verification':self.latest_candidate=event
        if stage=='selection':self.selected=event
        if continuation:
            # Keep the most recent evidence of each outcome even after glyph
            # candidates fill the general per-frame event budget.
            self.continuity[(reason, evidence.get('blocker'))] = event
        if not full:self.events.append(event)

    def snapshot(self):
        return dict(version=1,counts=dict(self.counts),events=list(self.events),
                    dropped_events=self.dropped,latest_candidate=self.latest_candidate,selected=self.selected,
                    continuity=list(self.continuity.values()))
