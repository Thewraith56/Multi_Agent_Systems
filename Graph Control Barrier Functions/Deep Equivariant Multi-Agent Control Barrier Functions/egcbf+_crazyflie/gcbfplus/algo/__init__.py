from .base import MultiAgentController
from .gcbf import GCBF
from .gcbf_plus import GCBFPlus


def make_algo(algo: str, **kwargs) -> MultiAgentController:
    if algo == 'gcbf':
        return GCBF(**kwargs)
    elif algo == 'gcbf+':
        return GCBFPlus(**kwargs)
    else:
        raise ValueError(f'Unknown algorithm: {algo}')
