"""
PRIME MAHORAGA — Tournament Submission (FAF-242 Team #07)
Conservative 3-Layer ML Architecture for Prisoner's Dilemma
Bayesian Inference + Context Tree Weighting + Adaptive Tit-for-Tat
"""

import random
import math

# Global state management for strategy function
_state = {
    'initialized': False,
    'post': {},  # Posterior probabilities
    'ctw': {},   # Context Tree Weighting dictionary
    'confirmed_passive': False,
    'ever_retaliated': False,
}

ARCHETYPES = {
    'allcoop': {(1,1):0.99,(1,0):0.99,(0,1):0.99,(0,0):0.99,'start':0.99},
    'alldef':  {(1,1):0.01,(1,0):0.01,(0,1):0.01,(0,0):0.01,'start':0.01},
    'tft':     {(1,1):0.97,(1,0):0.03,(0,1):0.97,(0,0):0.03,'start':0.99},
    'gentft':  {(1,1):0.97,(1,0):0.30,(0,1):0.97,(0,0):0.30,'start':0.99},
    'random':  {(1,1):0.50,(1,0):0.50,(0,1):0.50,(0,0):0.50,'start':0.50},
    'grudger': {(1,1):0.97,(1,0):0.02,(0,1):0.02,(0,0):0.02,'start':0.97},
    'noisy':   {(1,1):0.82,(1,0):0.18,(0,1):0.82,(0,0):0.18,'start':0.97},
    'pavlov':  {(1,1):0.97,(1,0):0.03,(0,1):0.03,(0,0):0.97,'start':0.97},
}

def _reset_state():
    """Initialize state for a new match."""
    n = len(ARCHETYPES)
    _state['post'] = {a: 1/n for a in ARCHETYPES}
    _state['ctw'] = {}
    _state['confirmed_passive'] = False
    _state['ever_retaliated'] = False
    _state['initialized'] = True

def _bayes_update(pm, pt, obs):
    """Update posterior beliefs using Bayes' rule."""
    ctx = (pm, pt) if pm is not None else 'start'
    unnorm = {}
    for arch, params in ARCHETYPES.items():
        p_c = params.get(ctx, 0.5)
        unnorm[arch] = (p_c if obs==1 else 1-p_c) * _state['post'][arch]
    total = sum(unnorm.values()) or 1e-12
    _state['post'] = {a: v/total for a,v in unnorm.items()}

def _p(*archs):
    """Get cumulative posterior probability for given archetypes."""
    return sum(_state['post'].get(a, 0) for a in archs)

def _ctw_update(oh):
    """Update Context Tree Weighting model with opponent history."""
    if not oh:
        return
    obs = oh[-1]
    for d in range(min(8, len(oh)-1)+1):
        ctx = tuple(oh[-d-1:-1]) if d > 0 else ()
        if ctx not in _state['ctw']: 
            _state['ctw'][ctx] = [0.5, 0.5]
        _state['ctw'][ctx][0 if obs else 1] += 1

def _ctw_predict(oh):
    """Predict opponent's next move using CTW."""
    if not oh: 
        return 0.5
    probs, weights = [], []
    for d in range(min(8, len(oh))+1):
        ctx = tuple(oh[-d:]) if d > 0 else ()
        a, b = _state['ctw'].get(ctx, [0.5, 0.5])
        n = a + b
        probs.append(a/n)
        weights.append(math.sqrt(n))
    tw = sum(weights) or 1
    return sum(w*p/tw for w,p in zip(weights,probs))

def _ctw_confidence(oh):
    """Get confidence level in CTW prediction."""
    if not oh: 
        return 0.0
    n = sum(_state['ctw'].get(tuple(oh[-1:]), [0.5, 0.5]))
    return min(1.0, (n-1)/30)

def _adaptivetft(mh, oh):
    """Adaptive Tit-for-Tat with forgiveness logic."""
    if not oh: 
        return 1
    n = len(oh)
    co = sum(oh)/n
    
    # Defect if opponent is all-defecting
    if n >= 10 and co < 0.15: 
        return 0
    
    window = oh[-10:]
    vol = 0.0
    if len(window) >= 6:
        m = sum(window)/len(window)
        vol = (sum((x-m)**2 for x in window)/len(window))**0.5
    
    rd = window.count(0)/min(10,n)
    
    # Forgive if conditions are right
    if oh[-1] == 0:
        forgive = 0.20 if (vol > 0.35 and rd < 0.85) else 0.0
        return 1 if random.random() < forgive else 0
    
    return 1

def strategy(my_history, opponent_history):
    """
    Main strategy function for tournament submission.
    Converts list indices (my_history, opponent_history) to decision.
    
    Args:
        my_history: List of past moves as 'C' or 'D' strings
        opponent_history: List of opponent's past moves as 'C' or 'D' strings
    
    Returns:
        'C' (Cooperate) or 'D' (Defect)
    """
    
    # Reset state at START OF EACH NEW MATCH (when both histories are empty)
    # Critical fix: Tournament plays multiple matches; must reset beliefs between opponents
    if len(my_history) == 0 and len(opponent_history) == 0:
        _reset_state()
    
    # Convert string histories to int histories (C=1, D=0)
    mh = [1 if move == 'C' else 0 for move in my_history]
    oh = [1 if move == 'C' else 0 for move in opponent_history]
    
    n = len(mh)
    
    # Update beliefs based on opponent's last move
    if n >= 1:
        pm = mh[-2] if n >= 2 else None
        pt = oh[-2] if n >= 2 else None
        _bayes_update(pm, pt, oh[-1])
        _ctw_update(oh)
        
        # Track if we've been exploited or retaliated
        if mh[-1] == 0 and oh[-1] == 1:
            _state['confirmed_passive'] = True
        if mh[-1] == 1 and oh[-1] == 0:
            _state['ever_retaliated'] = True
    
    # Compute opponent's cooperation rate
    co = sum(oh)/len(oh) if oh else 1.0
    
    # Override 1: Opponent is all-defecting
    if n >= 15 and (_p('alldef') > 0.80 or (n >= 20 and co < 0.08)):
        return 'D'
    
    # Override 2: Reactive exploit (opponent is passive)
    if _state['confirmed_passive'] and not _state['ever_retaliated']:
        p = _ctw_predict(oh)
        if p > 0.88 and _ctw_confidence(oh) > 0.6:
            if n % 8 == 0:
                return 'D'
        return 'C'
    
    # Override 3: ML-enhanced forgiveness
    if oh and oh[-1] == 0 and not _state['ever_retaliated']:
        if _ctw_predict(oh) > 0.60 and _p('noisy','gentft','pavlov','random') > 0.45:
            return 'C'
    
    # Default: Adaptive TFT
    move = _adaptivetft(mh, oh)
    return 'C' if move == 1 else 'D'