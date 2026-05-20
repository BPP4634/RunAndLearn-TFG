"""Reward functions optimized for platformer speedrun.

Supports:
- Sonic The Hedgehog (Genesis)
- Super Mario World (SNES)
- Mega Man 2 (NES) - Boss fight optimized
- Super Castlevania IV (SNES) - Boss fight optimized
- Generic platformers
"""

import numpy as np
from typing import Dict, Any


# ============================================================================
# SONIC THE HEDGEHOG - FIXED
# Perfect playthrough: 93.4% RIGHT, 3.8% B+RIGHT, 2.8% A+DOWN (spin dash)
# ============================================================================

"""Reward functions optimized for platformer speedrun."""

import numpy as np
from typing import Dict, Any

# ============================================================================
# SONIC THE HEDGEHOG - UPDATED WITH ACTION REWARDS
# New mapping: 13 actions (0-12)
#   8=CHARGE_SPIN_DASH, 9=CHARGE_SPIN_DASH_LEFT, 10=CHARGE_SPIN_DASH_RIGHT
#   11=LEFT_JUMP_ATTACK, 12=RIGHT_JUMP_ATTACK
# ============================================================================

# Global variables for Sonic spin dash tracking
_sonic_spin_dash_charging = False
_sonic_spin_dash_charge_frames = 0
_sonic_was_crouching = False
# Global variables for stuck detection
_sonic_x_history = []  # Track last N X positions
_sonic_max_x_reached = 0
_sonic_frames_since_max_x = 0

def sonic_speedrun_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    
    global _sonic_spin_dash_charging, _sonic_spin_dash_charge_frames
    global _sonic_was_crouching
    global _sonic_x_history, _sonic_max_x_reached, _sonic_frames_since_max_x
    
    reward = 0.0
    dx = 0
    current_x = 0
        
    # ================================================================
    # 1. PROGRESS REWARD
    # ================================================================
    if 'x' in info and 'x' in prev_info:
        try:
            current_x = float(info['x'])
            prev_x = float(prev_info.get('x', current_x))
            dx = current_x - prev_x
            
            # Track X history and max X reached
            _sonic_x_history.append(current_x)
            if len(_sonic_x_history) > 60:
                _sonic_x_history.pop(0)
            
            # Update max X and frames since
            if current_x > _sonic_max_x_reached:
                _sonic_max_x_reached = current_x
                _sonic_frames_since_max_x = 0
            else:
                _sonic_frames_since_max_x += 1
            
            if dx > 0:
                reward += dx * 0.5
                if dx > 2.0:  reward += 1.0
                elif dx > 1.0: reward += 0.5
                elif dx > 0.5: reward += 0.2
                if dx > 4.0: reward += 2.0
            elif dx < 0:
                reward += dx * 1.0
                if dx < -2.0: reward -= 1.0
            else:
                reward -= 0.1
        except (TypeError, ValueError):
            pass
        
    # ================================================================
    # 3. STAGNATION PENALTY (with real stuck detection)
    # ================================================================
    # Really stuck = haven't beaten max X in 60+ frames
    is_really_stuck = (_sonic_max_x_reached > 0 and 
                       _sonic_frames_since_max_x > 60 and
                       len(_sonic_x_history) >= 60)
    
    if steps_stuck > stuck_threshold:
        penalty = 1.0 + (steps_stuck - stuck_threshold) * 0.1
        reward -= min(penalty, 5.0)
    
    # Extra penalty for real stuck (ramp sliding, obstacle, etc.)
    if is_really_stuck and not steps_stuck > stuck_threshold:
        reward -= 0.5    
        
    # ================================================================
    # 4. RINGS
    # ================================================================
    if 'rings' in info and 'rings' in prev_info:
        try:
            rings_diff = float(info['rings']) - float(prev_info.get('rings', info['rings']))
            if rings_diff > 0:   reward += rings_diff * 0.5
            elif rings_diff < 0: reward += rings_diff * 0.1
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 5. SCORE
    # ================================================================
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0: reward += score_diff * 0.01
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 6. LEVEL COMPLETION
    # ================================================================
    if info.get('act', 1) > prev_info.get('act', 1):
        reward += 100.0
    
    # ================================================================
    # 7. SPIN DASH SEQUENCE (updated for correct mechanics)
    # ================================================================
    is_stuck = steps_stuck > 15
    
    # PHASE 1: CROUCH (DOWN) - prepare to charge
    if action == 6:      # DOWN
        _sonic_was_crouching = True
        if is_stuck or is_really_stuck:
            reward += 6.0  # Good: crouching when stuck
        else:
            reward += 0.2  # Crouching without reason = neutral
    
    # PHASE 2: CHARGE SPIN DASH (DOWN+B, no RIGHT)
    elif action == 8:    # DOWN+B = CHARGE SPIN DASH
        if _sonic_was_crouching or _sonic_spin_dash_charging:
            _sonic_spin_dash_charging = True
            _sonic_spin_dash_charge_frames += 1
            # Reward for charging (more frames = more charge = faster release)
            reward += 6.0 + 0.2 * min(_sonic_spin_dash_charge_frames, 20)
            
            if is_stuck or is_really_stuck:
                reward += 2.0  # Extra bonus for charging when stuck
        else:
            # Didn't crouch first = can't charge properly
            reward -= 0.3
    
    # PHASE 3: RELEASE (RIGHT or NOOP after charging)
    elif action in [0, 2] and _sonic_spin_dash_charging:
        # Released DOWN after charging!
        charge_bonus = min(_sonic_spin_dash_charge_frames, 20) * 0.5
        reward += 5.0 + charge_bonus
        
        # Extra bonus if release results in high speed
        if dx > 6.0:   reward += 8.0
        elif dx > 4.0: reward += 4.0
        
        _sonic_spin_dash_charging = False
        _sonic_spin_dash_charge_frames = 0
    
    # Reset charging if doing other actions
    elif action not in [6, 8]:
        _sonic_spin_dash_charging = False
        _sonic_spin_dash_charge_frames = 0
    
    # Track crouching state
    if action != 6:
        _sonic_was_crouching = False
    
    # ================================================================
    # 8. ACTION REWARDS
    # ================================================================
    if action == 2:        # RIGHT
        if is_stuck or is_really_stuck:
            reward -= 5.0
        else:
            reward += 1.0
    elif action == 8 or action == 6:      # CHARGE SPIN DASH (DOWN+B) or DOWN
        # Already handled above
        pass
    elif action == 5 or action == 12:  # RIGHT_JUMP / B+RIGHT
        if is_stuck:
            reward += 2.0
        elif is_really_stuck:
            reward -=1.5
        elif dx > 3.0:
            reward += 0.5
        else:
            reward -= 0.5
    elif action in [1, 4, 9, 11]:  # LEFT actions
        reward -= 1.0
    elif action in [0, 3, 7, 10]:   # Other actions
        reward -= 0.5
    
    # ================================================================
    # 9. OVERCOME OBSTACLE BONUS
    # ================================================================
    if dx > 6.0:
        if is_stuck:
            reward += 5.0
        elif is_really_stuck: 
            reward += 10.0
    
    # ================================================================
    # 10. ENVIRONMENT REWARD
    # ================================================================
    reward += env_reward * 0.1
    
    return float(reward)

def sonic_exploration_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """
    Sonic exploration: gentle penalties, encourages discovery.
    Use for first ~200 episodes.
    """
    reward = 0.0
    dx = 0
    is_stuck = steps_stuck > 20
        
    # ================================================================
    # 1. PROGRESS REWARD: MOVEMENT TO THE RIGHT
    # ================================================================
    if 'x' in info and 'x' in prev_info:
        try:
            current_x = float(info['x'])
            prev_x = float(prev_info.get('x', current_x))
            dx = current_x - prev_x
            
            if dx > 0:
                reward += dx * 0.3
                if dx > 2.0:  reward += 0.5
            elif dx < 0:
                reward += dx * 0.1
            else:
                reward -= 0.05
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 2. TOTAL PROGRESS REWARD (only if moved)
    # ================================================================
    if 'x' in info and dx > 0:
        try:
            x_position = float(info['x'])
            if x_position > 5000:   reward += 30.0
            elif x_position > 3000: reward += 15.0
            elif x_position > 2000: reward += 8.0
            elif x_position > 1000: reward += 3.0
            elif x_position > 500:  reward += 1.0
            reward += x_position * 0.0001
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 3. STAGNATION PENALTY (gentle)
    # ================================================================
    if steps_stuck > stuck_threshold * 2:
        reward -= 0.5
    
    # ================================================================
    # 4. RINGS
    # ================================================================
    if 'rings' in info and 'rings' in prev_info:
        try:
            rings_diff = float(info['rings']) - float(prev_info.get('rings', info['rings']))
            if rings_diff > 0:
                reward += rings_diff * 0.3
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 5. LEVEL COMPLETION
    # ================================================================
    if info.get('act', 1) > prev_info.get('act', 1):
        reward += 100.0
    
    # ================================================================
    # 6. ACTION REWARDS (gentle for exploration)
    # ================================================================
    if action == 2:        # RIGHT
        reward += 0.5
    elif action == 6:      # DOWN (crouch)
        reward += 0.2
    elif action == 8:      # CHARGE SPIN DASH (DOWN+B)
        reward += 0.3
    elif action in [5, 12]:  # RIGHT_JUMP / B+RIGHT
        reward += 0.3
    elif action in [1, 4, 9, 11]:  # LEFT actions
        reward -= 0.3
    elif action in [0, 3, 7, 10]:   # Other actions
        reward -= 0.1
    
    return float(reward)

def sonic_aggressive_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """
    Sonic aggressive: speedrun focus, heavy penalties.
    Use after ~500 episodes.
    """
    reward = 0.0
    dx = 0
    is_stuck = steps_stuck > 10
    
    # ================================================================
    # 1. PROGRESS REWARD: MOVEMENT TO THE RIGHT
    # ================================================================
    if 'x' in info and 'x' in prev_info:
        try:
            current_x = float(info['x'])
            prev_x = float(prev_info.get('x', current_x))
            dx = current_x - prev_x
            
            if dx > 0:
                reward += dx * 0.8
                if dx > 2.0:  reward += 2.0
                if dx > 4.0:  reward += 5.0
            elif dx < 0:
                reward += dx * 2.0
                if dx < -2.0: reward -= 3.0
            else:
                reward -= 0.3
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 2. TOTAL PROGRESS REWARD (only if moved)
    # ================================================================
    if 'x' in info and dx > 0:
        try:
            x_position = float(info['x'])
            if x_position > 5000:   reward += 50.0
            elif x_position > 3000: reward += 25.0
            elif x_position > 2000: reward += 10.0
            elif x_position > 1000: reward += 5.0
            elif x_position > 500:  reward += 2.0
            reward += x_position * 0.002
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 3. STAGNATION PENALTY (HARD)
    # ================================================================
    if steps_stuck > stuck_threshold:
        penalty = 2.0 + (steps_stuck - stuck_threshold) * 0.2
        reward -= min(penalty, 10.0)
    
    # ================================================================
    # 4. RINGS
    # ================================================================
    if 'rings' in info and 'rings' in prev_info:
        try:
            rings_diff = float(info['rings']) - float(prev_info.get('rings', info['rings']))
            if rings_diff > 0:   reward += rings_diff * 0.5
            elif rings_diff < 0: reward += rings_diff * 0.2
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 5. SCORE
    # ================================================================
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0:
                reward += score_diff * 0.02
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 6. LEVEL COMPLETION
    # ================================================================
    if info.get('act', 1) > prev_info.get('act', 1):
        reward += 200.0
    
    # ================================================================
    # 7. ACTION REWARDS (aggressive speedrun focus)
    # ================================================================
    if action == 2:        # RIGHT
        reward += 1.5
    elif action == 6:      # DOWN (crouch)
        reward += 0.6
    elif action == 8:      # CHARGE SPIN DASH (DOWN+B)
        reward += 0.9
    elif action in [5, 12]:  # RIGHT_JUMP / B+RIGHT
        reward += 0.6
    elif action in [1, 4, 9, 11]:  # LEFT actions
        reward -= 0.9
    elif action in [0, 3, 7, 10]:   # Other actions
        reward -= 0.3
    
    return float(reward)

# ============================================================================
# SUPER MARIO WORLD - REWARD FUNCTIONS FOR NEW MAPPING (v2)
# ============================================================================
# Mapping reference:
#   10 = RIGHT_ATTACK (→+X) ~83% in perfect play
#   12 = RIGHT_JUMP_ATTACK (→+A+X) ~15% in perfect play
#   3  = JUMP (A)
#   5  = RIGHT_JUMP (→+A)
#   6  = DOWN
#   7  = UP
#   8  = ATTACK (X alone)
# ============================================================================

# Global variables
_mario_jump_frames = 0
_mario_stuck_jump_streak = 0
_mario_was_stuck = False
_mario_stuck_x = 0
_mario_stuck_frames = 0

def mario_speedrun_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """
    Mario OPTIMIZED for new mapping:
    10=RIGHT_ATTACK (→+X, 83%), 12=RIGHT_JUMP_ATTACK (→+A+X, 15%)
    """
    global _mario_jump_frames, _mario_stuck_jump_streak, _mario_was_stuck
    global _mario_stuck_x, _mario_stuck_frames
    reward = 0.0
    
    # ================================================================
    # 1. PROGRESS (X absolute)
    # ================================================================
    x_key = 'absolute_x' if 'absolute_x' in info else 'x'
    dx = 0
    current_x = 0
    if x_key in info and x_key in prev_info:
        try:
            current_x = float(info[x_key])
            prev_x = float(prev_info.get(x_key, current_x))
            dx = current_x - prev_x
            
            if dx > 0:
                reward += dx * 0.5
                _mario_was_stuck = False
                _mario_stuck_jump_streak = 0
                _mario_stuck_frames = 0
                
                # Bonus for RIGHT_ATTACK (action 10) - 83% of perfect play
                if action == 10:
                    if dx >= 6.0:
                        reward += 5.0
                    elif dx >= 4.0:
                        reward += 3.0
                    elif dx >= 2.0:
                        reward += 1.5
                    elif dx >= 1.0:
                        reward += 0.5
                
                # Bonus for RIGHT_JUMP_ATTACK (action 12) - 15% of perfect play
                elif action == 12:
                    if dx >= 4.0:
                        reward += 3.0
                    elif dx >= 2.0:
                        reward += 1.0
                
                # Bonus for RIGHT only (action 2)
                elif action == 2:
                    if dx >= 3.0:
                        reward += 1.0
                    elif dx >= 1.0:
                        reward += 0.3
                    
            elif dx < -0.5:
                reward += dx * 0.2
            else:
                reward -= 0.08
                if _mario_stuck_frames == 0:
                    _mario_stuck_x = current_x
                _mario_stuck_frames += 1
                
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 2. STUCK DETECTION + JUMP REWARD
    # ================================================================
    is_stuck = steps_stuck > 10
    is_very_stuck = steps_stuck > 30
    
    # Jump actions in new mapping: 3=JUMP(A), 5=RIGHT_JUMP(→+A), 12=RIGHT_JUMP_ATTACK(→+A+X)
    # Also 4=LEFT_JUMP, 11=LEFT_JUMP_ATTACK (useful when stuck facing left)
    is_jumping = action in [3, 4, 5, 11, 12]
    is_running = action == 10  # RIGHT_ATTACK
    is_best_jump = action == 12  # RIGHT_JUMP_ATTACK = best jump
    
    if is_stuck and is_jumping:
        _mario_stuck_jump_streak += 1
        reward += 5.0  # Base reward for jumping when stuck
        
        # Escalating reward for sustained jumping
        if _mario_stuck_jump_streak >= 20:
            reward -= 4.0
        elif _mario_stuck_jump_streak >= 2:
            streak_bonus = 2.0 * (_mario_stuck_jump_streak - 1)
            reward += streak_bonus
        
        # Extra bonus for best jump types
        if is_best_jump:          # RIGHT_JUMP_ATTACK (12)
            reward += 3.0
        elif action == 5:         # RIGHT_JUMP (5)
            reward += 2.0
        elif action == 3:         # JUMP only (3)
            reward += 0.5
        elif action == 11:        # LEFT_JUMP_ATTACK (11)
            reward -= 0.8
        elif action == 4:         # LEFT_JUMP (4)
            reward -= 0.5
            
    elif is_stuck and is_running:
        reward -= 0.5
        _mario_stuck_jump_streak = 0
        
    elif not is_jumping:
        _mario_stuck_jump_streak = 0
    
    if is_very_stuck and not is_jumping:
        reward -= 2.0
    
    # ================================================================
    # 3. OVERCOME OBSTACLE BONUS
    # ================================================================
    if dx > 5.0 and _mario_was_stuck:
        reward += 15.0
    
    _mario_was_stuck = is_stuck
    
    # ================================================================
    # 4. ACTION BONUS (based on perfect play data)
    # ================================================================
    if action == 10:       # RIGHT_ATTACK (83%)
        reward += 0.3
    elif action == 12:     # RIGHT_JUMP_ATTACK (15%)
        reward += 0.2
    elif action == 2:      # RIGHT only
        reward += 0.05
    elif action == 5:      # RIGHT_JUMP
        reward += 0.1
    
    # ================================================================
    # 5. PENALTY FOR USELESS ACTIONS (0% in perfect play)
    # ================================================================
    if action == 0:        # NOOP
        reward -= 0.5
    elif action == 1:      # LEFT only
        reward -= 0.5
    elif action == 4:      # LEFT_JUMP
        reward -= 0.5
    elif action == 9:      # LEFT_ATTACK
        reward -= 0.5
    elif action == 11:     # LEFT_JUMP_ATTACK
        reward -= 0.5
    
    # These are situationally useful
    elif action == 3:      # JUMP only (A)
        if not is_stuck:
            reward -= 0.3
    elif action == 8:      # ATTACK only (X) - useless alone
        reward -= 0.4
    
    # Neutral for UP/DOWN (rarely used, might be needed for pipes/vines)
    elif action == 6:      # DOWN
        reward -= 0.1
    elif action == 7:      # UP
        reward -= 0.1
    
    # ================================================================
    # 6. COINS
    # ================================================================
    if 'coins' in info and 'coins' in prev_info:
        try:
            coins_diff = float(info['coins']) - float(prev_info.get('coins', info['coins']))
            if coins_diff > 0:
                reward += 15.0 * coins_diff
            elif coins_diff < 0 and float(prev_info.get('coins', 0)) >= 99 and float(info.get('coins', 0)) == 0:
                reward += 50.0  # 1-up!
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 7. SCORE
    # ================================================================
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0:
                reward += score_diff * 0.03
                if score_diff in [200, 400]:
                    reward += 20.0  # Enemy stomp bonus
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 8. POWER-UPS
    # ================================================================
    if 'status' in info and 'status' in prev_info:
        try:
            if str(prev_info.get('status', '')) == 'Small' and str(info['status']) != 'Small':
                reward += 50.0
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 9. STAGNATION
    # ================================================================
    if steps_stuck > stuck_threshold:
        penalty = 1.0 + (steps_stuck - stuck_threshold) * 0.2
        reward -= min(penalty, 8.0)
    
    # ================================================================
    # 10. TERMINAL EVENTS
    # ================================================================
    if info.get('level_completed', False):
        reward += 1000.0
    
    if info.get('death', False):
        reward -= 50.0
    
    reward += env_reward * 0.1
    
    return float(reward)

def mario_exploration_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """Mario exploration: more tolerant, incentivizes RIGHT_ATTACK (action 10)."""
    reward = 0.0
    
    x_key = 'absolute_x' if 'absolute_x' in info else 'x'
    if x_key in info and x_key in prev_info:
        try:
            dx = float(info[x_key]) - float(prev_info.get(x_key, info[x_key]))
            if dx > 0:
                reward += dx * 0.3
                if action == 10 and dx >= 3.0:
                    reward += 2.0
                elif action == 12 and dx >= 2.0:
                    reward += 1.0
        except (TypeError, ValueError):
            pass
    
    # Bonus for trying correct actions
    if action == 10:       # RIGHT_ATTACK
        reward += 0.1
    elif action == 12:     # RIGHT_JUMP_ATTACK
        reward += 0.05
    elif action == 5:      # RIGHT_JUMP
        reward += 0.03
    
    # Soft penalty for useless actions
    if action == 0:        # NOOP
        reward -= 0.1
    elif action in [1, 4, 9, 11]:  # LEFT variants
        reward -= 0.1
    elif action == 8:      # ATTACK alone (X)
        reward -= 0.05
    
    if 'coins' in info and 'coins' in prev_info:
        try:
            coins_diff = float(info['coins']) - float(prev_info.get('coins', info['coins']))
            if coins_diff > 0:
                reward += 10.0 * coins_diff
        except (TypeError, ValueError):
            pass
    
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0:
                reward += score_diff * 0.02
        except (TypeError, ValueError):
            pass
    
    if 'status' in info and 'status' in prev_info:
        try:
            if str(prev_info.get('status', '')) == 'Small' and str(info['status']) != 'Small':
                reward += 40.0
        except (TypeError, ValueError):
            pass
    
    if steps_stuck > stuck_threshold * 2:
        reward -= 0.3
    
    if info.get('level_completed', False):
        reward += 1000.0
    
    if info.get('death', False):
        reward -= 30.0
    
    return float(reward)

def mario_aggressive_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """Mario aggressive: speedrun. Maximum demand for RIGHT_ATTACK (action 10)."""
    reward = 0.0
    
    x_key = 'absolute_x' if 'absolute_x' in info else 'x'
    if x_key in info and x_key in prev_info:
        try:
            dx = float(info[x_key]) - float(prev_info.get(x_key, info[x_key]))
            if dx > 0:
                reward += dx * 0.7
                
                # Extreme bonus for RIGHT_ATTACK (action 10)
                if action == 10:
                    if dx >= 6.0:
                        reward += 8.0
                    elif dx >= 4.0:
                        reward += 5.0
                    elif dx >= 2.0:
                        reward += 2.0
                
                # Bonus for RIGHT_JUMP_ATTACK (action 12)
                elif action == 12:
                    if dx >= 4.0:
                        reward += 4.0
                    elif dx >= 2.0:
                        reward += 1.5
                        
            elif dx < -0.5:
                reward += dx * 0.5
            else:
                reward -= 0.15
        except (TypeError, ValueError):
            pass
    
    # Aggressive bonus for correct actions
    if action == 10:       # RIGHT_ATTACK (83.5% in perfect play)
        reward += 0.3
    elif action == 12:     # RIGHT_JUMP_ATTACK (15.1% in perfect play)
        reward += 0.15
    elif action == 5:      # RIGHT_JUMP
        reward += 0.05
    
    # VERY STRONG PENALTY for useless actions (0% in perfect play)
    if action == 0:        # NOOP
        reward -= 1.0
    elif action == 1:      # LEFT only
        reward -= 1.0
    elif action == 4:      # LEFT_JUMP
        reward -= 1.0
    elif action == 9:      # LEFT_ATTACK
        reward -= 1.0
    elif action == 11:     # LEFT_JUMP_ATTACK
        reward -= 1.0
    elif action == 3:      # JUMP only (A)
        reward -= 0.8
    elif action == 8:      # ATTACK only (X)
        reward -= 0.6
    
    if 'coins' in info and 'coins' in prev_info:
        try:
            coins_diff = float(info['coins']) - float(prev_info.get('coins', info['coins']))
            if coins_diff > 0:
                reward += 20.0 * coins_diff
        except (TypeError, ValueError):
            pass
    
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0:
                reward += score_diff * 0.05
                if score_diff in [200, 400]:
                    reward += 30.0
        except (TypeError, ValueError):
            pass
    
    if steps_stuck > stuck_threshold:
        penalty = 2.0 + (steps_stuck - stuck_threshold) * 0.3
        reward -= min(penalty, 10.0)
    
    if info.get('level_completed', False):
        reward += 1500.0
    
    if info.get('death', False):
        reward -= 80.0
    
    return float(reward)

# ============================================================================
# MEGA MAN 2 - NAVIGATION + BOSS FIGHT WITH needs_right
# ============================================================================

_boss_hit_streak_megaman = 0
_megaman_needs_right = 1
_megaman_max_x = 0
_megaman_last_bonus_x = 0
_megaman_x_stuck_frames = 0
_megaman_min_progress = 50


def megaman_speedrun_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """
    Mega Man 2 - Navigation + Boss Fight.
    Escalating penalty for not reaching new max X.
    """
    global _boss_hit_streak_megaman, _megaman_needs_right
    global _megaman_max_x, _megaman_x_stuck_frames, _megaman_last_bonus_x
    reward = 0.0
    dx = 0.0
    
    x_key = 'absolute_x' if 'absolute_x' in info else 'x'
    
    # ================================================================
    # 1. PROGRESS + MAX X TRACKING
    # ================================================================
    current_x = 0
    if x_key in info:
        try:
            current_x = float(info[x_key])
        except (TypeError, ValueError):
            pass
    
    if x_key in info and x_key in prev_info:
        try:
            prev_x = float(prev_info.get(x_key, current_x))
            dx = current_x - prev_x
            
            if dx > 0:
                reward += dx * 0.3
            
            if current_x > _megaman_max_x:
                _megaman_max_x = current_x
                
                if current_x - _megaman_last_bonus_x >= _megaman_min_progress:
                    progress_bonus = (current_x - _megaman_last_bonus_x) * 2.0
                    reward += progress_bonus
                    _megaman_last_bonus_x = current_x
                    _megaman_x_stuck_frames = 0
                    _megaman_needs_right = 1
                else:
                    _megaman_x_stuck_frames = 0
                    
            elif current_x <= _megaman_max_x:
                _megaman_x_stuck_frames += 1
                
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 2. NEEDS_RIGHT LOGIC
    # ================================================================
    is_stuck = steps_stuck > 15
    
    if _megaman_x_stuck_frames > 60 and _megaman_needs_right == 1:
        _megaman_needs_right = -1
    elif _megaman_x_stuck_frames > 60 and _megaman_needs_right == -1:
        _megaman_needs_right = 1
    
    # ================================================================
    # 3. BOSS COMBAT
    # ================================================================
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            if boss_damage > 0:
                reward += boss_damage * 4.0
                _boss_hit_streak_megaman += 1
                if _boss_hit_streak_megaman >= 2:
                    reward += boss_damage * 2.0
                if float(info['boss_health']) == 0:
                    reward += 1000.0
                    _boss_hit_streak_megaman = 0
            else:
                _boss_hit_streak_megaman = 0
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 4. SURVIVAL
    # ================================================================
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff < 0:
                damage_taken = abs(health_diff)
                reward -= damage_taken * 3.0
                if float(info.get('health', 0)) < 5:
                    reward -= damage_taken * 5.0
        except (TypeError, ValueError):
            pass
    
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 50.0 * abs(lives_diff)
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 5. ACTION REWARDS
    # ================================================================
    nr = _megaman_needs_right
    boss_present = 'boss_health' in info and float(info.get('boss_health', 0)) > 0
    
    if action == 2:        # RIGHT
        reward += 1.0 * nr
    elif action == 10:     # RIGHT_ATTACK
        base = 1.0 if boss_present else (0.5 if dx > 0 else 0.2)
        reward += base * nr
    elif action == 5:      # RIGHT_JUMP
        base = 2.0 if is_stuck else (0.5 if dx > 2.0 else 0.1)
        reward += base * nr
    elif action == 12:     # RIGHT_JUMP_ATTACK
        base = 1.5 if boss_present else (2.0 if is_stuck else 0.3)
        reward += base * nr
    
    elif action == 1:      # LEFT
        reward -= 1.0 * nr
    elif action == 9:      # LEFT_ATTACK
        base = 0.3 if boss_present else 0.2
        reward -= base * nr
    elif action == 4:      # LEFT_JUMP
        base = 2.0 if is_stuck else 0.5
        reward -= base * nr
    elif action == 11:     # LEFT_JUMP_ATTACK
        base = 0.5 if boss_present else (2.0 if is_stuck else 0.3)
        reward -= base * nr
    
    elif action == 8:      # ATTACK = SHOOT
        reward += 0.5 if boss_present else 0.1
    elif action == 3:      # JUMP
        reward += 1.0 if is_stuck else -0.1
    elif action == 6:      # DOWN
        reward += 0.3 if is_stuck else -0.1
    elif action == 7:      # UP
        reward += 0.3 if is_stuck else -0.2
    elif action == 0:      # NOOP
        reward -= 0.5
    
    # ================================================================
    # 6. ESCALATING STAGNATION PENALTY
    # ================================================================
    if _megaman_x_stuck_frames > 30:
        # Use a safer formula that caps at 50
        # Instead of exponential, use quadratic: penalty = 0.001 * (frames - 30)^2
        stuck_duration = min(_megaman_x_stuck_frames - 30, 300)  # Cap at 300 frames
        penalty = 0.001 * (stuck_duration ** 2)
        reward -= min(penalty, 50.0)    
    # ================================================================
    # 7. TERMINAL EVENTS
    # ================================================================
    if info.get('level_completed', False):
        reward += 1000.0
    
    if info.get('death', False):
        reward -= 50.0
    
    reward += env_reward * 0.1
    return float(reward)

def megaman_exploration_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """MegaMan exploration: more tolerant, encourages right movement."""
    reward = 0.0
    dx = 0.0
    is_stuck = steps_stuck > 20
    
    if 'x' in info and 'x' in prev_info:
        try:
            dx = float(info['x']) - float(prev_info.get('x', info['x']))
            if dx > 0:
                reward += dx * 0.3
        except (TypeError, ValueError):
            pass
    
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            if boss_damage > 0:
                reward += boss_damage * 3.0
                if float(info['boss_health']) == 0:
                    reward += 800.0
        except (TypeError, ValueError):
            pass
    
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff < 0:
                reward -= 2.0 * abs(health_diff)
        except (TypeError, ValueError):
            pass
    
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 30.0
        except (TypeError, ValueError):
            pass
    
    # Action rewards (gentle)
    if action == 2:
        reward += 0.3
    elif action == 10:
        reward += 0.3
    elif action in [5, 12]:
        if is_stuck:
            reward += 1.0
        elif dx > 2.0:
            reward += 0.3
    elif action == 8:
        reward += 0.1
    elif action == 0:
        reward -= 0.1
    
    if steps_stuck > stuck_threshold * 2:
        reward -= 0.5
    
    return float(reward)

def megaman_aggressive_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """MegaMan aggressive: speedrun focus."""
    reward = 0.0
    dx = 0.0
    is_stuck = steps_stuck > 10
    boss_present = 'boss_health' in info and float(info.get('boss_health', 0)) > 0
    
    if 'x' in info and 'x' in prev_info:
        try:
            dx = float(info['x']) - float(prev_info.get('x', info['x']))
            if dx > 0:
                reward += dx * 0.7
                if dx > 2.0:
                    reward += 1.5
        except (TypeError, ValueError):
            pass
    
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            if boss_damage > 0:
                reward += boss_damage * 6.0
                if float(info['boss_health']) == 0:
                    reward += 1500.0
        except (TypeError, ValueError):
            pass
    
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff < 0:
                reward -= 5.0 * abs(health_diff)
        except (TypeError, ValueError):
            pass
    
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 100.0
        except (TypeError, ValueError):
            pass
    
    # Action rewards (aggressive)
    if action == 2:
        reward += 0.8
    elif action == 10:
        if boss_present:
            reward += 2.0
        elif dx > 0:
            reward += 1.0
        else:
            reward -= 0.2
    elif action in [5, 12]:
        if is_stuck:
            reward += 3.0
        elif boss_present:
            reward += 1.0
        elif dx > 2.0:
            reward += 0.5
        else:
            reward -= 0.5
    elif action == 8:
        if boss_present:
            reward += 1.0
        else:
            reward -= 0.1
    elif action == 1:
        if boss_present:
            reward += 0.2  # Dodging allowed
        else:
            reward -= 0.5
    elif action == 0:
        reward -= 1.0
    elif action in [3, 6, 7]:
        if is_stuck:
            reward += 0.5
        else:
            reward -= 0.3
    
    if steps_stuck > stuck_threshold:
        penalty = 2.0 + (steps_stuck - stuck_threshold) * 0.3
        reward -= min(penalty, 10.0)
    
    return float(reward)

# ============================================================================
# SUPER CASTLEVANIA IV - BOSS FIGHT OPTIMIZED
# ============================================================================

boss_hit_streak_castlevania = 0

def castlevania_speedrun_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """
    Super Castlevania IV - Optimized for boss fight in first level.
    
    Formula: R = R_progress + R_combat + R_survival + R_exploration + R_positioning - P_stagnation
    """
    global _boss_hit_streak_castlevania
    reward = 0.0
    
    # ================================================================
    # 1. R_progress = α · dx · (1 + D_right)
    #    α = 0.5, D_right = 0.2
    # ================================================================
    if 'x' in info and 'x' in prev_info:
        try:
            dx = float(info['x']) - float(prev_info.get('x', info['x']))
            
            if dx > 0:
                reward += dx * 0.5  # α = 0.5 (higher than MegaMan, longer level)
                
                if action in [2, 5, 6, 7, 10]:
                    reward += dx * 0.2  # D_right
                    
            elif dx < -0.5:
                reward += dx * 0.2
            else:
                reward -= 0.05
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 2. R_combat = R_boss_damage + R_enemy_death - P_missed_attack
    # ================================================================
    
    # 2a. Boss damage
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            
            if boss_damage > 0:
                reward += boss_damage * 4.0  # β = 4.0 (whip harder to use)
                
                # Combo bonus
                _boss_hit_streak_castlevania += 1
                
                if _boss_hit_streak_castlevania >= 2:
                    reward += boss_damage * 4.0 * 0.5  # C_critical = 0.5
                
                if float(info['boss_health']) == 0:
                    reward += 500.0
                    _boss_hit_streak_castlevania = 0
            else:
                _boss_hit_streak_castlevania = 0
                
                if action in [8, 9, 10]:
                    reward -= 0.1  # δ = 0.1 (more penalty)
                    
        except (TypeError, ValueError):
            pass
    
    # 2b. Enemy death (γ = 30-50)
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff > 0:
                if score_diff >= 100:
                    reward += 50.0  # γ = 50 for large enemies
                elif score_diff >= 30:
                    reward += 30.0  # γ = 30 for small enemies
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 3. R_survival + R_item
    # ================================================================
    
    # 3a. Items collected (ε = 15 for hearts, 10 for money)
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff > 0:
                reward += health_diff * 15.0  # ε = 15 for hearts
        except (TypeError, ValueError):
            pass
    
    # 3b. Damage received
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            
            if health_diff < 0:
                damage_taken = abs(health_diff)
                reward -= damage_taken * 4.0  # ζ = 4.0
                
                if float(info.get('health', 0)) < 5:
                    reward -= damage_taken * 4.0 * 3.75  # S_critical = 3.75
                    
        except (TypeError, ValueError):
            pass
    
    # 3c. Death
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 60.0 * abs(lives_diff)  # η = 60
        except (TypeError, ValueError):
            pass
    
    # 3d. Fall into void (detection by sudden death with high Y)
    if info.get('death', False) and 'y' in info:
        try:
            if float(info.get('y', 0)) > 200:  # Falling
                reward -= 80.0  # θ = 80
        except (TypeError, ValueError):
            pass
    
    # ================================================================
    # 4. R_exploration = R_vertical
    #    λ = 0.3 for using stairs/crouching
    # ================================================================
    if action in [6, 7]:  # DOWN or UP
        reward += 0.3  # λ = 0.3
    
    # ================================================================
    # 5. R_positioning = μ / (dist_boss + 1)
    # ================================================================
    if 'boss_health' in info and float(info.get('boss_health', 100)) > 0:
        reward += 0.2  # μ = 0.2
    
    # ================================================================
    # 6. P_stagnation
    # ================================================================
    if steps_stuck > stuck_threshold:
        if steps_stuck < 30:
            nu = 1.5
        elif steps_stuck < 60:
            nu = 3.0
        else:
            nu = 5.0
        
        penalty = nu * (steps_stuck - stuck_threshold) * 0.05
        reward -= min(penalty, 8.0)
    
    reward += env_reward * 0.1
    return float(reward)


def castlevania_exploration_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """Castlevania exploration."""
    reward = 0.0
    
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            if boss_damage > 0:
                reward += boss_damage * 3.0
                if float(info['boss_health']) == 0:
                    reward += 400.0
        except (TypeError, ValueError):
            pass
    
    if 'x' in info and 'x' in prev_info:
        try:
            dx = float(info['x']) - float(prev_info.get('x', info['x']))
            if dx > 0:
                reward += dx * 0.3
        except (TypeError, ValueError):
            pass
    
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff >= 30:
                reward += 25.0
        except (TypeError, ValueError):
            pass
    
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff > 0:
                reward += health_diff * 10.0
            elif health_diff < 0:
                reward -= 2.5 * abs(health_diff)
        except (TypeError, ValueError):
            pass
    
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 40.0
        except (TypeError, ValueError):
            pass
    
    if steps_stuck > stuck_threshold * 2:
        reward -= 0.5
    
    return float(reward)


def castlevania_aggressive_reward(
        env_reward: float,
        info: Dict[str, Any],
        prev_info: Dict[str, Any],
        steps_stuck: int = 0,
        stuck_threshold: int = 20,
        action: int = -1,
        ram: np.ndarray = None) -> float:
    """Castlevania aggressive."""
    reward = 0.0
    
    if 'boss_health' in info and 'boss_health' in prev_info:
        try:
            boss_damage = float(prev_info.get('boss_health', 0)) - float(info['boss_health'])
            if boss_damage > 0:
                reward += boss_damage * 6.0
                if float(info['boss_health']) == 0:
                    reward += 800.0
        except (TypeError, ValueError):
            pass
    
    if 'x' in info and 'x' in prev_info:
        try:
            dx = float(info['x']) - float(prev_info.get('x', info['x']))
            if dx > 0:
                reward += dx * 0.7
        except (TypeError, ValueError):
            pass
    
    if 'score' in info and 'score' in prev_info:
        try:
            score_diff = float(info['score']) - float(prev_info.get('score', info['score']))
            if score_diff >= 30:
                reward += 40.0
        except (TypeError, ValueError):
            pass
    
    if 'health' in info and 'health' in prev_info:
        try:
            health_diff = float(info['health']) - float(prev_info.get('health', info['health']))
            if health_diff > 0:
                reward += health_diff * 20.0
            elif health_diff < 0:
                reward -= 6.0 * abs(health_diff)
        except (TypeError, ValueError):
            pass
    
    if 'lives' in info and 'lives' in prev_info:
        try:
            lives_diff = int(float(info['lives'])) - int(float(prev_info.get('lives', info['lives'])))
            if lives_diff < 0:
                reward -= 100.0
        except (TypeError, ValueError):
            pass
    
    if steps_stuck > stuck_threshold:
        penalty = 2.5 + (steps_stuck - stuck_threshold) * 0.3
        reward -= min(penalty, 10.0)
    
    return float(reward)


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def get_game_reward(game_name: str, phase: str = 'training'):
    """Get the appropriate reward function."""
    
    if 'Sonic' in game_name:
        if phase == 'exploration':
            print("  🔍 SONIC EXPLORATION")
            return sonic_exploration_reward
        elif phase == 'aggressive':
            print("  🎯 SONIC AGGRESSIVE")
            return sonic_aggressive_reward
        else:
            print("  🦔 SONIC SPEEDRUN")
            return sonic_speedrun_reward
    
    elif 'Mario' in game_name:
        if phase == 'exploration':
            print("  🔍 MARIO EXPLORATION")
            return mario_exploration_reward
        elif phase == 'aggressive':
            print("  🎯 MARIO AGGRESSIVE")
            return mario_aggressive_reward
        else:
            print("  🍄 MARIO SPEEDRUN")
            return mario_speedrun_reward
    
    elif 'MegaMan' in game_name or 'Mega Man' in game_name:
        if phase == 'exploration':
            print("  🔍 MEGAMAN EXPLORATION")
            return megaman_exploration_reward
        elif phase == 'aggressive':
            print("  🎯 MEGAMAN AGGRESSIVE")
            return megaman_aggressive_reward
        else:
            print("  🤖 MEGAMAN SPEEDRUN")
            return megaman_speedrun_reward
    
    elif 'Castlevania' in game_name:
        if phase == 'exploration':
            print("  🔍 CASTLEVANIA EXPLORATION")
            return castlevania_exploration_reward
        elif phase == 'aggressive':
            print("  🎯 CASTLEVANIA AGGRESSIVE")
            return castlevania_aggressive_reward
        else:
            print("  🦇 CASTLEVANIA SPEEDRUN")
            return castlevania_speedrun_reward
    
    else:
        print(f"  🎮 GENERIC")
        def generic_reward(env_reward, info, prev_info, steps_stuck=0, stuck_threshold=20, action=-1, ram=None):
            reward = env_reward
            if 'x' in info and 'x' in prev_info:
                try:
                    dx = float(info['x']) - float(prev_info.get('x', info['x']))
                    if dx > 0:
                        reward += dx * 0.5
                except (TypeError, ValueError):
                    pass
            if steps_stuck > stuck_threshold:
                reward -= 1.0
            return float(reward)
        return generic_reward