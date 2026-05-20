"""Game-specific wrappers for platformer games.

Wrappers included:
- ActionMappingWrapper: Maps universal actions to game buttons
- FrameSkipWrapper: Repeats actions for sustained movement
- FramePreprocessingWrapper: Grayscale + resize + stack frames
- SimpleRetroWrapper: Stagnation tracking + max steps + level detection + death detection
"""

import gymnasium as gym
import numpy as np
import cv2
from typing import Dict, List, Union, Optional, Tuple


class ActionMappingWrapper(gym.ActionWrapper):
    """Wrapper to convert universal actions to game-specific button combinations."""
    
    def __init__(self, env: gym.Env, action_mapping: Dict[int, List[int]]):
        super().__init__(env)
        self.action_mapping = action_mapping
        self.universal_action_space = gym.spaces.Discrete(len(action_mapping))
        self.game_action_space = env.action_space
    
    def action(self, universal_action: Union[int, np.ndarray]) -> np.ndarray:
        if isinstance(universal_action, np.ndarray):
            universal_action = universal_action.item()
        universal_action = int(universal_action)
        button_combo = self.action_mapping.get(universal_action, [0])
        
        if isinstance(self.game_action_space, gym.spaces.MultiBinary):
            game_action = np.zeros(self.game_action_space.n, dtype=np.int8)
            for i, pressed in enumerate(button_combo):
                if i < len(game_action) and pressed:
                    game_action[i] = 1
            return game_action
        else:
            return np.array(button_combo)


class FrameSkipWrapper(gym.Wrapper):
    """CRITICAL: Repeats action for multiple frames. Needed for sustained movement."""
    
    def __init__(self, env: gym.Env, skip: int = 4):
        super().__init__(env)
        self.skip = skip
    
    def step(self, action):
        total_reward = 0.0
        last_obs = None
        last_info = None
        terminated = False
        truncated = False
        
        for i in range(self.skip):
            obs, reward, term, trunc, info = self.env.step(action)
            total_reward += reward
            last_obs = obs
            last_info = info
            terminated = terminated or term
            truncated = truncated or trunc
            if terminated or truncated:
                break
        
        return last_obs, total_reward, terminated, truncated, last_info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info


class FramePreprocessingWrapper(gym.ObservationWrapper):
    """Preprocess frames: grayscale -> resize 84x84 -> stack 4 frames."""
    
    def __init__(self, env: gym.Env, stack_size: int = 4, 
                 resize_shape: Tuple[int, int] = (84, 84)):
        super().__init__(env)
        self.stack_size = stack_size
        self.resize_shape = resize_shape
        self.frame_buffer = np.zeros((stack_size, resize_shape[0], resize_shape[1]), dtype=np.uint8)
        self.frame_count = 0
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(stack_size, resize_shape[0], resize_shape[1]),
            dtype=np.uint8
        )
    
    def observation(self, obs: np.ndarray) -> np.ndarray:
        processed_frame = self._preprocess_frame(obs)
        return self._stack_frames(processed_frame)
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        return cv2.resize(gray, self.resize_shape, interpolation=cv2.INTER_AREA)
    
    def _stack_frames(self, frame: np.ndarray) -> np.ndarray:
        self.frame_buffer[self.frame_count % self.stack_size] = frame
        self.frame_count += 1
        if self.frame_count < self.stack_size:
            return np.repeat(self.frame_buffer[:1], self.stack_size, axis=0)
        else:
            indices = [(self.frame_count - 1 - i) % self.stack_size 
                      for i in range(self.stack_size)]
            return self.frame_buffer[indices]
    
    def reset(self, **kwargs):
        self.frame_buffer.fill(0)
        self.frame_count = 0
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info


class SimpleRetroWrapper(gym.Wrapper):
    """
    Wrapper for retro games with advanced detection.
    
    Features:
    - Max steps per episode
    - Stagnation detection
    - DEATH DETECTION:
      * Sonic: info['lives']
      * Mario: info['lives']
      * MegaMan: RAM[0x00A8] (Lives) or RAM[0x06C0] (Health = 0)
      * Castlevania: info['lives'] or health = 0
    - LEVEL COMPLETE DETECTION:
      * Sonic: Any increment in the act (RAM[0xFE11, 0xFE10, 0xFF11])
      * Mario: RAM[0x0DAE] fade transition
      * MegaMan: RAM[0x06C1] (Boss Health = 0)
      * Castlevania: Boss Health = 0 or fade transition
    - MARIO ABSOLUTE X: (screen_count * 256) + info['x']
    """
    
    def __init__(self, env: gym.Env, max_steps: int = 10000,
                 detect_death: bool = True,
                 detect_level_complete: bool = True,
                 game_type: str = 'sonic',
                 death_warmup_frames: int = 60):
        super().__init__(env)
        self.max_steps = max_steps
        self.detect_death = detect_death
        self.detect_level_complete = detect_level_complete
        self.game_type = game_type
        self.death_warmup_frames = death_warmup_frames
        
        self.current_step = 0
        self._death_detection_enabled = False
        
        # Stagnation tracking
        self.prev_info = {}
        self.steps_stuck = 0
        
        # Death tracking
        self.prev_lives_info = None
        self.prev_lives_ram = None
        self.prev_health_ram = None
        self._ram_lives_stable = False
        self._stable_lives_count = 0
        
        # Level complete tracking
        self.level_completed = False
        self._act_values = {}          # Sonic: act tracking
        self.fade_history = []         # Mario/Castlevania: fade history
        self.prev_boss_health = None   # MegaMan/Castlevania: boss health
        
        # Mario: absolute X
        self.mario_screen_count = 0
        self.mario_prev_x = 0
        self.mario_absolute_x = 0
        
        # MegaMan: X tracking
        self.megaman_prev_x = 0
        self.megaman_screen_count = 0
        self.megaman_absolute_x = 0
        
        # Castlevania: additional tracking
        self._boss_hit_streak = 0
        self._boss_hit_streak_castlevania = 0
        
        print(f"    SimpleRetroWrapper: max_steps={max_steps}, game_type={game_type}")
        print(f"      detect_death={detect_death} (warmup={death_warmup_frames})")
        print(f"      detect_level_complete={detect_level_complete}")
    
    def _get_ram(self):
        """Get RAM from the base environment."""
        unwrapped = self.env
        for _ in range(10):
            if hasattr(unwrapped, 'get_ram'):
                return unwrapped.get_ram()
            if hasattr(unwrapped, 'env'):
                unwrapped = unwrapped.env
            else:
                break
        return None
    
    def _get_absolute_x_mario(self, info):
        """Calculate Mario absolute X by tracking screen changes."""
        if not isinstance(info, dict) or 'x' not in info:
            return self.mario_absolute_x
        
        try:
            current_x = int(float(info['x']))
        except (TypeError, ValueError):
            return self.mario_absolute_x
        
        if self.mario_prev_x > 200 and current_x < 50:
            self.mario_screen_count += 1
        
        self.mario_prev_x = current_x
        self.mario_absolute_x = (self.mario_screen_count * 256) + current_x
        
        return self.mario_absolute_x
    
    def _get_absolute_x_megaman(self, info):
        """Calculate MegaMan absolute X tracking screen changes."""
        if not isinstance(info, dict) or 'x' not in info:
            return self.megaman_absolute_x
        
        try:
            current_x = int(float(info['x']))
        except (TypeError, ValueError):
            return self.megaman_absolute_x
        
        if self.megaman_prev_x > 200 and current_x < 50:
            self.megaman_screen_count += 1
        
        self.megaman_prev_x = current_x
        self.megaman_absolute_x = (self.megaman_screen_count * 256) + current_x
        
        return self.megaman_absolute_x
    
    def _check_death(self, ram, info):
        """Detect death according to the game."""
        if not self._death_detection_enabled:
            return False
        
        if self.game_type == 'sonic':
            if isinstance(info, dict) and 'lives' in info:
                try:
                    current = int(float(info['lives']))
                    if self.prev_lives_info is not None and current < self.prev_lives_info:
                        if self.prev_lives_info > 0 and current >= 0:
                            return True
                    self.prev_lives_info = current
                except (TypeError, ValueError):
                    pass
        
        elif self.game_type == 'mario':
            if isinstance(info, dict) and 'lives' in info:
                try:
                    current = int(float(info['lives']))
                    if self.prev_lives_info is not None and current < self.prev_lives_info:
                        return True
                    self.prev_lives_info = current
                except (TypeError, ValueError):
                    pass
        
        elif self.game_type == 'megaman':
            # RAM[0x00A8] (Lives)
            if ram is not None and len(ram) > 0x00A8:
                current = int(ram[0x00A8])
                if not self._ram_lives_stable:
                    if self.prev_lives_ram is not None and current == self.prev_lives_ram:
                        self._stable_lives_count += 1
                        if self._stable_lives_count >= 3:
                            self._ram_lives_stable = True
                    else:
                        self._stable_lives_count = 0
                    self.prev_lives_ram = current
                    return False
                
                if current < self.prev_lives_ram and self.prev_lives_ram > 0:
                    return True
                self.prev_lives_ram = current
            
            # RAM[0x06C0] (Health = 0)
            if ram is not None and len(ram) > 0x06C0:
                health = int(ram[0x06C0])
                if self.prev_health_ram is not None and self.prev_health_ram > 0 and health == 0:
                    return True
                self.prev_health_ram = health
            
            # info['lives'] / info['health']
            if isinstance(info, dict):
                if 'lives' in info:
                    try:
                        current = int(float(info['lives']))
                        if self.prev_lives_info is not None and current < self.prev_lives_info:
                            return True
                        self.prev_lives_info = current
                    except (TypeError, ValueError):
                        pass
                if 'health' in info:
                    try:
                        current = int(float(info['health']))
                        if self.prev_health_ram is not None and self.prev_health_ram > 0 and current == 0:
                            return True
                    except (TypeError, ValueError):
                        pass
        
        elif self.game_type == 'castlevania':
            # info['lives']
            if isinstance(info, dict) and 'lives' in info:
                try:
                    current = int(float(info['lives']))
                    if self.prev_lives_info is not None and current < self.prev_lives_info:
                        return True
                    self.prev_lives_info = current
                except (TypeError, ValueError):
                    pass
            
            # Health = 0
            if isinstance(info, dict) and 'health' in info:
                try:
                    current = int(float(info['health']))
                    if self.prev_health_ram is not None and self.prev_health_ram > 0 and current == 0:
                        return True
                    self.prev_health_ram = current
                except (TypeError, ValueError):
                    pass
        
        return False
    
    def _check_level_complete(self, ram, info):
        """Detect level completion according to the game."""
        if ram is None:
            return False, None
        
        if self.game_type == 'sonic':
            # Sonic: any increment in the act
            act_addrs = [0xFE11, 0xFE10, 0xFF11]
            for addr in act_addrs:
                if len(ram) > addr:
                    current_act = int(ram[addr])
                    if addr not in self._act_values:
                        self._act_values[addr] = current_act
                    else:
                        prev = self._act_values[addr]
                        if current_act > prev:
                            self._act_values[addr] = current_act
                            return True, f'sonic_act_change_0x{addr:04X}_{prev}_to_{current_act}'
                        self._act_values[addr] = current_act
        
        elif self.game_type == 'mario':
            # Mario: fade transition
            if len(ram) > 0x0DAE:
                current_fade = int(ram[0x0DAE])
                self.fade_history.append(current_fade)
                if len(self.fade_history) > 30:
                    self.fade_history.pop(0)
                
                if len(self.fade_history) >= 10 and self.current_step > 300:
                    recent_max = max(self.fade_history[-10:])
                    if recent_max >= 10 and current_fade <= 3:
                        return True, 'mario_fade_transition'
            
            # Mario: flag or level_end in info
            if isinstance(info, dict):
                if info.get('level_end', False):
                    return True, 'mario_level_end'
                if info.get('flag_reached', False):
                    return True, 'mario_flag_reached'
        
        elif self.game_type == 'megaman':
            # MegaMan: Boss Health = 0
            if len(ram) > 0x06C1:
                boss_health = int(ram[0x06C1])
                if self.prev_boss_health is not None and self.prev_boss_health > 0 and boss_health == 0:
                    return True, 'megaman_boss_defeated'
                self.prev_boss_health = boss_health
            
            if isinstance(info, dict) and 'boss_health' in info:
                try:
                    boss_health_info = int(float(info['boss_health']))
                    if self.prev_boss_health is not None and self.prev_boss_health > 0 and boss_health_info == 0:
                        return True, 'megaman_boss_defeated_info'
                except (TypeError, ValueError):
                    pass
        
        elif self.game_type == 'castlevania':
            # Castlevania: Boss Health = 0
            if isinstance(info, dict) and 'boss_health' in info:
                try:
                    boss_health = int(float(info['boss_health']))
                    if self.prev_boss_health is not None and self.prev_boss_health > 0 and boss_health == 0:
                        return True, 'castlevania_boss_defeated'
                    self.prev_boss_health = boss_health
                except (TypeError, ValueError):
                    pass
            
            # Castlevania: fade transition (fallback)
            if len(ram) > 0x0DAE:
                current_fade = int(ram[0x0DAE])
                self.fade_history.append(current_fade)
                if len(self.fade_history) > 30:
                    self.fade_history.pop(0)
                
                if len(self.fade_history) >= 10 and self.current_step > 300:
                    recent_max = max(self.fade_history[-10:])
                    if recent_max >= 10 and current_fade <= 3:
                        return True, 'castlevania_fade_transition'
        
        return False, None
    
    def step(self, action):
        """Execute step with all detections."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.current_step += 1
        
        # Enable death detection after warmup
        if self.current_step >= self.death_warmup_frames and not self._death_detection_enabled:
            self._death_detection_enabled = True
        
        # Calculate absolute X for Mario
        if self.game_type == 'mario':
            self._get_absolute_x_mario(info)
            if isinstance(info, dict):
                info['absolute_x'] = self.mario_absolute_x
                info['screen_count'] = self.mario_screen_count
                
        # MegaMan absolute X
        if self.game_type == 'megaman':
            self._get_absolute_x_megaman(info)
            if isinstance(info, dict):
                info['absolute_x'] = self.megaman_absolute_x
                info['screen_count'] = self.megaman_screen_count

        # 1. Timeout
        if self.current_step >= self.max_steps:
            truncated = True
        
        # 2. Death detection
        if self.detect_death and not terminated:
            ram = self._get_ram()
            if self._check_death(ram, info):
                self.level_completed = False
                terminated = True
                reward -= 10.0
                if isinstance(info, dict):
                    info['death'] = True
        
        # 3. Level complete detection
        if self.detect_level_complete and not terminated:
            ram = self._get_ram()
            detected, method = self._check_level_complete(ram, info)
            
            if detected:
                self.level_completed = True
                terminated = True
                reward += 200.0
                if isinstance(info, dict):
                    info['level_completed'] = True
                    info['detection_method'] = method
        
        # 4. Stagnation detection
        if isinstance(info, dict) and self.prev_info:
            info_relevant = {k: v for k, v in info.items() 
                           if k in ['x', 'y', 'score', 'lives', 'rings', 'coins', 'act', 'health', 'boss_health', 'absolute_x']}
            prev_relevant = {k: v for k, v in self.prev_info.items() 
                           if k in ['x', 'y', 'score', 'lives', 'rings', 'coins', 'act', 'health', 'boss_health', 'absolute_x']}
            
            if info_relevant == prev_relevant:
                self.steps_stuck += 1
            else:
                self.steps_stuck = 0
        
        if isinstance(info, dict):
            self.prev_info = info.copy()
        else:
            self.prev_info = {}
        
        if isinstance(info, dict):
            info['steps_stuck'] = self.steps_stuck
            info['episode_step'] = self.current_step
            info['level_completed'] = self.level_completed
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        """Reset all tracking variables."""
        self.current_step = 0
        self._death_detection_enabled = False
        self._ram_lives_stable = False
        self._stable_lives_count = 0
        self.prev_info = {}
        self.steps_stuck = 0
        self.prev_lives_info = None
        self.prev_lives_ram = None
        self.prev_health_ram = None
        self._act_values = {}
        self.fade_history = []
        self.prev_boss_health = None
        self.level_completed = False
        self.mario_screen_count = 0
        self.mario_prev_x = 0
        self.mario_absolute_x = 0
        self._boss_hit_streak = 0
        self._boss_hit_streak_castlevania = 0
        self.megaman_screen_count = 0
        self.megaman_prev_x = 0
        self.megaman_absolute_x = 0
        return self.env.reset(**kwargs)