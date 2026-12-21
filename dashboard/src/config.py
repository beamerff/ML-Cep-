"""Experiment defaults reproduce the original CEP search."""
BASELINE = dict(name='Baseline repeat',seed=42,trees=16,depth=8,history=8,penalty=10)
LIMITS = dict(seed=(0,999999),trees=(1,128),depth=(2,30),history=(1,32),penalty=(1,100))

def settings(values):
    config=BASELINE | values
    for key,(low,high) in LIMITS.items():
        if type(config[key]) is not int or not low<=config[key]<=high:
            raise ValueError(key)
    return config

def depths(depth):
    return [max(1,depth-3),depth]
