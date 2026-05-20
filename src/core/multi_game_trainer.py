# multi_game_trainer.py
"""Multi-game trainer that uses YAML configuration for game-specific settings.

Supported games:
- Sonic The Hedgehog 2 (Genesis)
- Super Mario World (SNES)
- Mega Man 2 (NES)
- Super Castlevania IV (SNES)
- Generic platformers
"""

import numpy as np
import torch
import gymnasium as gym
from collections import deque
from typing import Dict, List, Optional, Any, Tuple
import matplotlib.pyplot as plt
from IPython.display import clear_output
import math
import time
import yaml
import os
from datetime import datetime
from pathlib import Path
import cv2

try:
    import stable_retro as retro
    print("✅ Using stable_retro")
except ImportError:
    try:
        import retro
        print("⚠️ Using retro (fallback)")
    except ImportError:
        raise ImportError(
            "Neither stable_retro nor retro is installed. "
            "Install with: pip install stable-retro"
        )

from .dqn_agent import DQNAgent
from .game_wrappers import (
    ActionMappingWrapper,
    FramePreprocessingWrapper,
    FrameSkipWrapper,
    SimpleRetroWrapper
)
from .reward_functions import get_game_reward


def get_fallback_mapping(game_type: str) -> Dict[int, List[int]]:
    """Get fallback hardcoded mapping for a game type."""
    
    # SONIC MAPPING (12 buttons)
    sonic_mapping = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT
        3:  [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # JUMP (B)
        4:  [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP
        5:  [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],    # UP
        8:  [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # ATTACK (A+DOWN)
        9:  [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],    # LEFT_ATTACK
        10: [0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],    # RIGHT_ATTACK
        11: [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP_ATTACK
        12: [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP_ATTACK
    }
    
    # MARIO MAPPING (12 buttons)
    mario_mapping = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT
        3:  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],    # JUMP (A)
        4:  [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],    # LEFT_JUMP
        5:  [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],    # RIGHT_JUMP
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],    # UP
        8:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],    # ATTACK (X)
        9:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],    # LEFT_ATTACK
        10: [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0],    # RIGHT_ATTACK
        11: [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],    # LEFT_JUMP_ATTACK
        12: [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0],    # RIGHT_JUMP_ATTACK
    }
    
    # MEGAMAN MAPPING (9 buttons)
    megaman_mapping = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0],    # RIGHT
        3:  [0, 0, 0, 0, 0, 0, 0, 0, 1],    # JUMP (A)
        4:  [0, 0, 0, 0, 0, 0, 1, 0, 1],    # LEFT_JUMP (LEFT + A)
        5:  [0, 0, 0, 0, 0, 0, 0, 1, 1],    # RIGHT_JUMP (RIGHT + A)
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0],    # UP
        8:  [1, 0, 0, 0, 0, 0, 0, 0, 0],    # ATTACK = SHOOT (B)
        9:  [1, 0, 0, 0, 0, 0, 1, 0, 0],    # LEFT_ATTACK
        10: [1, 0, 0, 0, 0, 0, 0, 1, 0],    # RIGHT_ATTACK
        11: [1, 0, 0, 0, 0, 0, 1, 0, 1],    # LEFT_JUMP_ATTACK
        12: [1, 0, 0, 0, 0, 0, 0, 1, 1],    # RIGHT_JUMP_ATTACK
    }

    # CASTLEVANIA MAPPING (12 buttons)
    castlevania_mapping = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT
        3:  [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # JUMP (B)
        4:  [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP
        5:  [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],    # UP
        8:  [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # ATTACK = WHIP (Y)
        9:  [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_ATTACK
        10: [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_ATTACK
        11: [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP_ATTACK
        12: [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP_ATTACK
    }
    
    if game_type == 'mario':
        return mario_mapping
    elif game_type == 'megaman':
        return megaman_mapping
    elif game_type == 'castlevania':
        return castlevania_mapping
    else:
        return sonic_mapping


def load_action_mappings_from_yaml(yaml_config: Dict[str, Any]) -> Dict[str, Dict[int, List[int]]]:
    """Load action mappings from YAML configuration."""
    mappings = {}
    
    training_games = yaml_config.get('training_games', [])
    
    print(f"\n📝 Loading action mappings from YAML...")
    print(f"   Found {len(training_games)} games in YAML")
    
    for game in training_games:
        if isinstance(game, dict):
            game_name = game['name']
            game_type = game.get('game_type', 'sonic')
            action_mapping = game.get('action_mapping', {}).get('universal_to_game', {})
            
            if not action_mapping:
                print(f"   ⚠️ No action mapping found for {game_name}, using fallback for {game_type}")
                mappings[game_name] = get_fallback_mapping(game_type)
            else:
                # Convert string/int arrays to int lists
                converted_mapping = {}
                for action_id, button_combo in action_mapping.items():
                    action_id = int(action_id)
                    if isinstance(button_combo, list):
                        converted_mapping[action_id] = [int(b) for b in button_combo]
                    else:
                        converted_mapping[action_id] = [int(button_combo)]
                
                mappings[game_name] = converted_mapping
                print(f"   ✅ Loaded mapping for {game_name} ({len(converted_mapping)} actions)")
        elif isinstance(game, str):
            # Handle case where game is just a string
            game_name = game
            # Try to infer game type from name
            if 'Mario' in game_name:
                game_type = 'mario'
            elif 'Sonic' in game_name:
                game_type = 'sonic'
            elif 'MegaMan' in game_name:
                game_type = 'megaman'
            elif 'Castlevania' in game_name:
                game_type = 'castlevania'
            else:
                game_type = 'sonic'
            
            print(f"   ⚠️ Game {game_name} is string, using fallback for {game_type}")
            mappings[game_name] = get_fallback_mapping(game_type)
            print(f"   📦 Using fallback mapping for {game_name}")
    
    return mappings


def load_reward_params_from_yaml(yaml_config: Dict[str, Any], game_name: str) -> Dict[str, Any]:
    """Load reward parameters from YAML configuration."""
    params = {}
    
    training_games = yaml_config.get('training_games', [])
    
    for game in training_games:
        if isinstance(game, dict) and game.get('name') == game_name:
            reward_config = game.get('reward_config', {})
            params.update(reward_config)
            break
    
    # Apply default values if not found
    defaults = {
        'dx_multiplier': 0.5,
        'rings_bonus': 10.0,
        'score_multiplier': 0.05,
        'level_complete_bonus': 1500.0,
        'death_penalty': -100.0,
        'stagnation_penalty_base': 1.0,
        'stagnation_penalty_increment': 0.15,
        'max_steps': 10000,
    }
    
    for key, default_value in defaults.items():
        if key not in params:
            params[key] = default_value
    
    return params


class MultiGameTrainer:
    """Trainer for multiple platformer games using DQN."""
    
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.category_config = self.config.get('category_config', {})
        self.universal_actions = self.config.get('universal_actions', [])
        self.training_games = self._get_training_games()
        
        # Load action mappings from YAML
        self.action_mappings = load_action_mappings_from_yaml(self.category_config)
        
        action_spaces = {
            game: len(mapping)
            for game, mapping in self.action_mappings.items()
        }
        
        print(f"\nTraining games: {', '.join(self.training_games)}")
        print(f"Action spaces: {action_spaces}")
        print(f"Frame skip: {self.config.get('frame_skip', 4)}")
        print(f"Reward phase: {self.config.get('reward_phase', 'training')}")
        print(f"Epsilon: {self.config.get('eps_start', 0.99)} → {self.config.get('eps_end', 0.05)}")
        
        self._print_action_mappings()
        
        self.agent = DQNAgent(
            input_shape=(4, 84, 84),
            action_spaces=action_spaces,
            device=self.device,
            buffer_size=self.config.get('buffer_size', 100000),
            batch_size=self.config.get('batch_size', 32),
            gamma=self.config.get('gamma', 0.99),
            lr=self.config.get('learning_rate', 0.0001),
            tau=self.config.get('tau', 1e-3),
            update_every=self.config.get('update_every', 100),
            eps_start=self.config.get('eps_start', 0.99),
            eps_end=self.config.get('eps_end', 0.05),
            eps_decay=self.config.get('eps_decay', 200)
        )
        
        self.envs = {}
        
        self.reward_phase = self.config.get('reward_phase', 'training')
        self.reward_functions = {}
        self.reward_params = {}
        for game_name in self.training_games:
            self.reward_functions[game_name] = get_game_reward(game_name, self.reward_phase)
            self.reward_params[game_name] = load_reward_params_from_yaml(self.category_config, game_name)
        
        self.scores = {game: [] for game in self.training_games}
        self.scores_window = {game: deque(maxlen=20) for game in self.training_games}
        self.lengths = {game: [] for game in self.training_games}
        self.max_positions = {game: [] for game in self.training_games}
        self.level_completions = {game: [] for game in self.training_games}
        self.deaths = {game: [] for game in self.training_games}
        self.epsilons = []
        self.losses = []
        self.episode_counter = 0
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Timestamp: {self.timestamp}")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"Loaded config from {config_path}")
            
            flat_config = {}
            
            if 'reward_config' in config:
                for key, value in config['reward_config'].items():
                    flat_config[key] = value
            
            if 'observation_space' in config:
                obs = config['observation_space']
                flat_config['frame_skip'] = obs.get('frame_skip', 4)
                flat_config['stack_frames'] = obs.get('stack_frames', 4)
                flat_config['resize'] = obs.get('resize', [84, 84])
                flat_config['normalize'] = obs.get('normalize', True)
            
            if 'training' in config:
                train = config['training']
                flat_config['curriculum_enabled'] = train.get('curriculum_enabled', True)
                flat_config['reward_phase'] = train.get('reward_phase', 'training')
                flat_config['num_episodes'] = train.get('num_episodes', 1000)
                flat_config['buffer_size'] = train.get('buffer_size', 100000)
                flat_config['batch_size'] = train.get('batch_size', 32)
                flat_config['gamma'] = train.get('gamma', 0.99)
                flat_config['learning_rate'] = train.get('learning_rate', 0.0001)
                flat_config['tau'] = train.get('tau', 0.001)
                flat_config['update_every'] = train.get('update_every', 100)
                flat_config['eps_start'] = train.get('eps_start', 0.99)
                flat_config['eps_end'] = train.get('eps_end', 0.05)
                flat_config['eps_decay'] = train.get('eps_decay', 500)
                flat_config['log_freq'] = train.get('log_freq', 10)
                flat_config['eval_freq'] = train.get('eval_freq', 100)
                flat_config['checkpoint_freq'] = train.get('checkpoint_freq', 500)
            
            # ADD: Read values from config root (for temporary configs)
            # These have priority over 'training' ones because they are added after
            for key in ['reward_phase', 'eps_start', 'eps_end', 'eps_decay',
                        'buffer_size', 'batch_size', 'gamma', 'learning_rate',
                        'tau', 'update_every', 'max_steps', 'stuck_threshold',
                        'frame_skip', 'log_freq', 'eval_freq', 'checkpoint_freq',
                        'num_episodes', 'speedrun_bonus_max', 'death_penalty_max']:
                if key in config:
                    flat_config[key] = config[key]
            
            flat_config['category_config'] = config
            flat_config['universal_actions'] = config.get('universal_actions', [])
            
            return flat_config
        
        # Default config if no file provided
        return {
            'training_games': ['SonicTheHedgehog2-Genesis-v0'],
            'num_episodes': 1000,
            'max_steps': 10000,
            'buffer_size': 100000,
            'batch_size': 32,
            'gamma': 0.99,
            'learning_rate': 0.0001,
            'tau': 1e-3,
            'update_every': 100,
            'eps_start': 0.99,
            'eps_end': 0.05,
            'eps_decay': 200,
            'stuck_threshold': 20,
            'frame_skip': 4,
            'reward_phase': 'training',
            'position_coefficient': 8.0,
            'time_penalty': -0.002,
            'death_penalty': -1.0,
            'level_complete_bonus': 100.0,
            'speedrun_bonus_max': 300,
            'death_penalty_max': 30,
            'eval_freq': 100,
            'checkpoint_freq': 500,
            'log_freq': 10,
            'curriculum_enabled': True,
        }
    
    def _get_training_games(self) -> List[str]:
        """Get the list of games from YAML config or flat config."""
        if 'category_config' in self.config and self.config['category_config']:
            yaml_config = self.config['category_config']
            if 'training_games' in yaml_config:
                games = yaml_config['training_games']
                # Supports both formats: list of strings or list of dicts
                if games and len(games) > 0:
                    if isinstance(games[0], dict):
                        return [g['name'] for g in games]
                    elif isinstance(games[0], str):
                        return games
                    else:
                        return [str(g) for g in games]
        
        # Flat format (temporary config)
        if 'training_games' in self.config:
            games = self.config['training_games']
            if isinstance(games, list):
                if len(games) > 0 and isinstance(games[0], dict):
                    return [g['name'] for g in games]
                elif len(games) > 0 and isinstance(games[0], str):
                    return games
                else:
                    return [str(g) for g in games]
        
        return ['SonicTheHedgehog2-Genesis-v0']
    
    def _print_action_mappings(self):
        universal_names = {
            0: "NO_OP", 1: "LEFT", 2: "RIGHT", 3: "JUMP",
            4: "LEFT_JUMP", 5: "RIGHT_JUMP", 6: "DOWN", 7: "UP",
            8: "ATTACK", 9: "LEFT_ATTACK", 10: "RIGHT_ATTACK",
            11: "LEFT_JUMP_ATTACK", 12: "RIGHT_JUMP_ATTACK"
        }
        
        print(f"\nAction mapping:")
        for game_name in self.training_games:
            print(f"  {game_name}:")
            if game_name in self.action_mappings:
                for action_id, buttons in self.action_mappings[game_name].items():
                    name = universal_names.get(action_id, f"ACT_{action_id}")
                    # Show truncated version for readability
                    buttons_str = str(buttons[:8]) + "..." if len(buttons) > 8 else str(buttons)
                    print(f"    {action_id:2d} ({name:15s}): {buttons_str}")
            else:
                print(f"    ⚠️ No mapping found for {game_name}")
    
    def _get_game_type(self, game_name: str) -> str:
        """Get game type from YAML or infer from name."""
        # Try to get from YAML first
        if 'category_config' in self.config:
            for game in self.config['category_config'].get('training_games', []):
                if isinstance(game, dict) and game.get('name') == game_name:
                    return game.get('game_type', 'sonic')
        
        # Fallback to name-based detection
        if 'Mario' in game_name:
            return 'mario'
        elif 'MegaMan' in game_name or 'Mega Man' in game_name:
            return 'megaman'
        elif 'Castlevania' in game_name:
            return 'castlevania'
        else:
            return 'sonic'
    
    def _get_game_specific_config(self, game_name: str, key: str, default=None):
        """Get game-specific configuration from YAML."""
        if 'category_config' in self.config:
            for game in self.config['category_config'].get('training_games', []):
                if isinstance(game, dict) and game.get('name') == game_name:
                    if key in game:
                        return game[key]
                    if key in game.get('reward_config', {}):
                        return game['reward_config'][key]
        return default
    
    def _create_env(self, game_name: str) -> gym.Env:
        try:
            print(f"  Creating environment: {game_name}")
            
            env = retro.make(
                game=game_name,
                state=retro.State.DEFAULT,
                scenario='scenario'
            )
            
            print(f"  ✅ Base environment created")
            print(f"     Observation: {env.observation_space.shape}")
            print(f"     Action space: {env.action_space}")
            
        except Exception as e1:
            print(f"  ⚠️ Error with retro.make: {e1}")
            try:
                print(f"  Trying gym.make...")
                env = gym.make(game_name)
                print(f"  ✅ Environment created with gym.make")
            except Exception as e2:
                print(f"  ⚠️ Error with gym.make: {e2}")
                try:
                    print("\n  📋 Available games:")
                    for game in retro.data.list_games():
                        print(f"    - {game}")
                except:
                    pass
                raise RuntimeError(f"Could not create environment for {game_name}")
        
        frame_skip = self.config.get('frame_skip', 4)
        env = FrameSkipWrapper(env, skip=frame_skip)
        print(f"  ✅ Frame Skip: {frame_skip}")
        
        resize = self.config.get('resize', [84, 84])
        stack = self.config.get('stack_frames', 4)
        env = FramePreprocessingWrapper(env, stack_size=stack, resize_shape=tuple(resize))
        print(f"  ✅ Preprocessing: {stack} frames @ {resize}")
        
        # Ensure we have mapping for this game
        if game_name not in self.action_mappings:
            print(f"  ⚠️ No mapping found for {game_name}, using fallback")
            game_type = self._get_game_type(game_name)
            self.action_mappings[game_name] = get_fallback_mapping(game_type)
        
        env = ActionMappingWrapper(env, self.action_mappings[game_name])
        print(f"  ✅ Action mapping: {len(self.action_mappings[game_name])} actions")
        
        game_type = self._get_game_type(game_name)
        max_steps = self._get_game_specific_config(game_name, 'max_steps', self.config.get('max_steps', 10000))
        
        env = SimpleRetroWrapper(
            env,
            max_steps=max_steps,
            detect_death=True,
            detect_level_complete=True,
            game_type=game_type,
        )
        print(f"  ✅ Wrapper stack complete (game_type={game_type}, max_steps={max_steps})")
        
        return env
    
    def _get_env(self, game_name: str) -> gym.Env:
        if game_name not in self.envs:
            try:
                self.envs[game_name] = self._create_env(game_name)
            except Exception as e:
                print(f"\n❌ ERROR CREATING ENVIRONMENT: {e}")
                raise
        return self.envs[game_name]
    
    def _preprocess_state(self, obs: np.ndarray) -> np.ndarray:
        if obs.dtype == np.uint8:
            obs = obs.astype(np.float32) / 255.0
        return obs
    
    def _get_action_names(self, game_name: str) -> Dict[int, str]:
        return {
            0: "NO_OP", 1: "LEFT", 2: "RIGHT", 3: "JUMP",
            4: "L_JMP", 5: "R_JMP", 6: "DOWN", 7: "UP",
            8: "ATTACK", 9: "L_ATK", 10: "R_ATK",
            11: "L_JPA", 12: "R_JPA"
        }
    
    def _get_game_info_str(self, info: Dict, game_name: str) -> str:
        if 'Sonic' in game_name:
            x = info.get('x', 'N/A')
            rings = info.get('rings', 'N/A')
            score = info.get('score', 'N/A')
            lives = info.get('lives', 'N/A')
            return f"x={x}, rings={rings}, score={score}, lives={lives}"
        elif 'Mario' in game_name:
            x = info.get('x', 'N/A')
            abs_x = info.get('absolute_x', 'N/A')
            coins = info.get('coins', 'N/A')
            score = info.get('score', 'N/A')
            lives = info.get('lives', 'N/A')
            return f"x={x}, abs_x={abs_x}, coins={coins}, score={score}, lives={lives}"
        elif 'MegaMan' in game_name:
            x = info.get('x', 'N/A')
            abs_x = info.get('absolute_x', 'N/A')
            health = info.get('health', 'N/A')
            boss_hp = info.get('boss_health', 'N/A')
            lives = info.get('lives', 'N/A')
            return f"x={x}, abs_x={abs_x}, hp={health}, boss={boss_hp}, lives={lives}"
        elif 'Castlevania' in game_name:
            x = info.get('x', 'N/A')
            health = info.get('health', 'N/A')
            boss_hp = info.get('boss_health', 'N/A')
            lives = info.get('lives', 'N/A')
            score = info.get('score', 'N/A')
            return f"x={x}, hp={health}, boss={boss_hp}, lives={lives}, score={score}"
        else:
            x = info.get('x', 'N/A')
            score = info.get('score', 'N/A')
            return f"x={x}, score={score}"
    
    def _calculate_final_reward(self, game_name: str, info: Dict,
                                episode_step: int, max_steps: int) -> float:
        final_reward = 0.0
        
        level_bonus = self._get_game_specific_config(game_name, 'level_complete_bonus', 50000)
        
        if info.get('level_completed', False):
            # DOMINANT speedrun bonus
            base_bonus = level_bonus
            steps_remaining = max_steps - episode_step
            speed_bonus = steps_remaining * 500000
            final_reward = base_bonus + speed_bonus
            
            print(f"      🏆 SPEEDRUN BONUS: +{final_reward:.0f} "
                f"({episode_step}/{max_steps} steps, "
                f"{steps_remaining} steps saved)")
        
        elif info.get('death', False):
            death_penalty_max = self._get_game_specific_config(game_name, 'death_penalty_max', 30)
            max_x_reached = 0
            
            if 'Mario' in game_name or 'MegaMan' in game_name:
                max_x_reached = float(info.get('absolute_x', 0))
            elif 'x' in info:
                try:
                    max_x_reached = float(info['x'])
                except (TypeError, ValueError):
                    pass
            
            goal_x = 255 if 'Mario' in game_name else 5000
            distance_ratio = max(0, 1.0 - (max_x_reached / max(1, goal_x)))
            final_reward = -death_penalty_max * distance_ratio
            
            print(f"      💀 DEATH PENALTY: {final_reward:.1f} "
                f"(max_x={max_x_reached:.0f}/{goal_x}, distance_ratio={distance_ratio:.2f})")
        
        return final_reward
    
    def train_episode(self, game_name: str, episode: int) -> Dict[str, Any]:
        env = self._get_env(game_name)
        
        obs, _ = env.reset()
        state = self._preprocess_state(obs)
        
        score = 0
        episode_step = 0
        max_steps = self._get_game_specific_config(game_name, 'max_steps', self.config.get('max_steps', 10000))
        stuck_threshold = self.config.get('stuck_threshold', 20)
        
        eps = self.agent.epsilon_by_episode(episode)
        
        prev_info = {}
        steps_stuck = 0
        prev_x = 0
        max_x = 0
        speed_streak = 0
        
        n_actions = len(self.action_mappings[game_name])
        action_counts = {i: 0 for i in range(n_actions)}
        episode_loss = 0
        loss_count = 0
        
        action_names = self._get_action_names(game_name)
        
        print(f"\n  🎮 Episode {episode} on {game_name} (ε={eps:.3f})")
        
        while episode_step < max_steps:
            action = self.agent.act(state, game_name, eps)
            action_counts[action] = action_counts.get(action, 0) + 1
            
            next_obs, env_reward, terminated, truncated, info = env.step(action)
            next_state = self._preprocess_state(next_obs)
            
            done = terminated or truncated
            
            # Get custom reward from reward function (which reads YAML params internally)
            reward = self.reward_functions[game_name](
                env_reward, info, prev_info, steps_stuck,
                action=action
            )
            
            # FIXED: Use absolute_x for Mario
            if 'Mario' in game_name:
                current_x = float(info.get('absolute_x', 0)) if isinstance(info, dict) else 0
            elif 'MegaMan' in game_name:
                current_x = float(info.get('absolute_x', 0)) if isinstance(info, dict) else 0
            elif 'x' in info and isinstance(info, dict):                
                try:
                    current_x = float(info['x'])
                except (TypeError, ValueError):
                    current_x = prev_x
            else:
                current_x = prev_x
            
            if current_x > max_x:
                max_x = current_x
            
            dx = current_x - prev_x
            if dx > 2.0:
                speed_streak += 1
                if speed_streak > 10:
                    reward += 0.5
            else:
                speed_streak = 0
            
            prev_x = current_x
            
            if isinstance(info, dict) and prev_info:
                info_relevant = {k: v for k, v in info.items()
                               if k in ['x', 'score', 'lives', 'rings', 'coins', 'act', 'absolute_x', 'health', 'boss_health']}
                prev_relevant = {k: v for k, v in prev_info.items()
                               if k in ['x', 'score', 'lives', 'rings', 'coins', 'act', 'absolute_x', 'health', 'boss_health']}
                
                if info_relevant == prev_relevant:
                    steps_stuck += 1
                else:
                    steps_stuck = 0
            
            prev_info = info.copy() if isinstance(info, dict) else {}
            
            if done and not truncated:
                final_reward = self._calculate_final_reward(
                    game_name, info if isinstance(info, dict) else {},
                    episode_step, max_steps
                )
                reward += final_reward
            
            score += reward
            
            loss = self.agent.step(state, action, reward, next_state, done)
            if loss is not None:
                episode_loss += loss
                loss_count += 1
            
            state = next_state
            episode_step += 1
            
            if episode_step % 100 == 0:
                top_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:3]
                action_str = ", ".join([f"{action_names.get(a, str(a))}:{c}" for a, c in top_actions])
                
                avg_loss = episode_loss / max(1, loss_count)
                game_info = self._get_game_info_str(
                    info if isinstance(info, dict) else {}, game_name
                )
                
                print(f"    Step {episode_step:5d} | Score: {score:7.1f} | ε: {eps:.3f} | "
                      f"Loss: {avg_loss:.4f} | Stuck: {steps_stuck:3d} | MaxX: {max_x:6.0f}")
                print(f"             Actions: {action_str} | {game_info}")
            
            if done:
                if isinstance(info, dict):
                    if info.get('level_completed', False):
                        print(f"    🏁 LEVEL COMPLETED! at step {episode_step}")
                    elif info.get('death', False):
                        print(f"    💀 DEATH at step {episode_step} (max_x={max_x:.0f})")
                    elif terminated:
                        print(f"    ✅ Episode ended at step {episode_step}")
                    else:
                        print(f"    ⏰ Timeout at step {episode_step}")
                break
        
        self.scores[game_name].append(score)
        self.scores_window[game_name].append(score)
        self.lengths[game_name].append(episode_step)
        self.max_positions[game_name].append(max_x)
        
        info_dict = info if isinstance(info, dict) else {}
        completed = 1 if info_dict.get('level_completed', False) else 0
        died = 1 if info_dict.get('death', False) else 0
        self.level_completions[game_name].append(completed)
        self.deaths[game_name].append(died)
        
        self.epsilons.append(eps)
        if loss_count > 0:
            self.losses.append(episode_loss / loss_count)
        
        avg_score_20 = np.mean(self.scores_window[game_name]) if self.scores_window[game_name] else score
        
        recent_completions = self.level_completions[game_name][-20:]
        success_rate = np.mean(recent_completions) * 100 if recent_completions else 0
        
        outcome = "🏁" if completed else ("💀" if died else "⏰")
        
        print(f"  {outcome} Ep {episode:4d} | Score: {score:7.1f} | "
              f"Avg20: {avg_score_20:7.1f} | MaxX: {max_x:6.0f} | "
              f"Steps: {episode_step:5d} | SR: {success_rate:5.1f}%")
        
        return {
            'game': game_name,
            'episode': episode,
            'score': score,
            'steps': episode_step,
            'epsilon': eps,
            'avg_score': avg_score_20,
            'max_x': max_x,
            'action_counts': action_counts,
            'avg_loss': episode_loss / max(1, loss_count),
            'completed': completed,
            'died': died,
            'success_rate': success_rate,
        }
    
    def train(self, num_episodes: int = None) -> Dict[str, List[float]]:
        if num_episodes is None:
            num_episodes = self.config.get('num_episodes', 1000)
        
        print(f"\n{'='*70}")
        print(f"🎮 STARTING TRAINING")
        print(f"{'='*70}")
        print(f"  Games: {', '.join(self.training_games)}")
        print(f"  Episodes: {num_episodes}")
        print(f"  Timestamp: {self.timestamp}")
        print(f"  Frame skip: {self.config.get('frame_skip', 4)}")
        print(f"  Reward phase: {self.reward_phase}")
        print(f"  Epsilon: {self.config.get('eps_start', 0.99)} → {self.config.get('eps_end', 0.05)}")
        print(f"{'='*70}\n")
        
        start_time = time.time()
        
        try:
            for episode in range(1, num_episodes + 1):
                game_name = np.random.choice(self.training_games)
                
                stats = self.train_episode(game_name, episode)
                self.episode_counter += 1
                
                if episode % self.config.get('log_freq', 10) == 0 or episode == 1:
                    self._log_progress(episode, stats)
                
                if episode % self.config.get('checkpoint_freq', 500) == 0 and episode > 0:
                    os.makedirs("results/models/checkpoints", exist_ok=True)
                    checkpoint_path = f"results/models/checkpoints/checkpoint_{self.timestamp}_ep{episode}.pt"
                    self.save_checkpoint(checkpoint_path)
        
        except KeyboardInterrupt:
            print("\n⚠️ Training interrupted by user")
        
        except Exception as e:
            print(f"\n❌ Error during training: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            elapsed = time.time() - start_time
            
            print(f"\n{'='*70}")
            print(f"✅ TRAINING FINISHED - {elapsed/60:.1f} minutes")
            print(f"{'='*70}")
            
            for game_name in self.training_games:
                scores = self.scores[game_name]
                if scores:
                    completions = sum(self.level_completions[game_name])
                    deaths = sum(self.deaths[game_name])
                    print(f"  {game_name}: {len(scores)} eps, Best: {max(scores):.1f}, "
                          f"Completions: {completions}, Deaths: {deaths}")
            
            os.makedirs("results/models/checkpoints", exist_ok=True)
            final_path = f"results/models/checkpoints/final_model_{self.timestamp}.pt"
            self.save_checkpoint(final_path)
            self.close()
        
        return self.scores
    
    def _log_progress(self, episode: int, stats: Dict):
        clear_output(wait=True)
        plt.close('all')
        
        fig = plt.figure(figsize=(16, 12))
        
        ax1 = plt.subplot(2, 3, 1)
        for game_name in self.training_games:
            scores = self.scores[game_name]
            if scores:
                ax1.plot(scores, label=game_name, alpha=0.8, linewidth=1)
        ax1.set_title('Scores', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(2, 3, 2)
        for game_name in self.training_games:
            scores = self.scores[game_name]
            if len(scores) >= 20:
                avg_scores = [np.mean(scores[max(0, i-19):i+1]) for i in range(len(scores))]
                ax2.plot(avg_scores, label=game_name, alpha=0.8, linewidth=2)
        ax2.set_title('Avg Score (20)', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(2, 3, 3)
        for game_name in self.training_games:
            lengths = self.lengths[game_name]
            if lengths:
                ax3.plot(lengths, label=game_name, alpha=0.8, linewidth=1)
        ax3.set_title('Lengths', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        ax4 = plt.subplot(2, 3, 4)
        for game_name in self.training_games:
            max_pos = self.max_positions[game_name]
            if max_pos:
                ax4.plot(max_pos, label=game_name, alpha=0.8, linewidth=1)
        ax4.set_title('Max X', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        ax5 = plt.subplot(2, 3, 5)
        for game_name in self.training_games:
            completions = self.level_completions[game_name]
            if completions:
                sr = [np.mean(completions[max(0, i-19):i+1])*100 for i in range(len(completions))]
                ax5.plot(sr, label=game_name, alpha=0.8, linewidth=2)
        ax5.set_title('Success Rate %', fontweight='bold')
        ax5.set_ylim(0, 100)
        ax5.axhline(y=50, color='orange', linestyle='--', alpha=0.5)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        ax6 = plt.subplot(2, 3, 6)
        if self.epsilons:
            ax6.plot(self.epsilons, linewidth=2)
        ax6.set_title('Epsilon', fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        plt.close(fig)
        
        print(f"\n📊 Episode {episode}")
        for game_name in self.training_games:
            scores = self.scores[game_name]
            if scores:
                avg20 = np.mean(list(self.scores_window[game_name])) if self.scores_window[game_name] else 0
                sr = np.mean(self.level_completions[game_name][-20:])*100 if self.level_completions[game_name] else 0
                print(f"  {game_name}: Score={scores[-1]:.1f}, Avg20={avg20:.1f}, SR={sr:.0f}%")
    
    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        checkpoint = {
            'episode': self.episode_counter,
            'agent_state_dict': self.agent.state_dict(),
            'scores': self.scores,
            'lengths': self.lengths,
            'max_positions': self.max_positions,
            'level_completions': self.level_completions,
            'deaths': self.deaths,
            'epsilons': self.epsilons,
            'losses': self.losses,
            'config': self.config,
            'timestamp': self.timestamp,
        }
        
        torch.save(checkpoint, path)
        print(f"💾 Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str):
        if not os.path.exists(path):
            print(f"❌ Checkpoint not found: {path}")
            return False
        
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        print(f"   Checkpoint keys: {list(checkpoint.keys())}")
        
        if 'agent_state_dict' in checkpoint:
            self.agent.load_state_dict(checkpoint['agent_state_dict'])
            print("   Format: agent_state_dict")
        elif 'qnetwork_local' in checkpoint:
            self.agent.load_state_dict(checkpoint)
            print("   Format: direct")
        else:
            print(f"❌ Unrecognized format")
            return False
        
        self.scores = checkpoint.get('scores', self.scores)
        self.lengths = checkpoint.get('lengths', self.lengths)
        self.max_positions = checkpoint.get('max_positions', self.max_positions)
        self.level_completions = checkpoint.get('level_completions', self.level_completions)
        self.deaths = checkpoint.get('deaths', self.deaths)
        self.epsilons = checkpoint.get('epsilons', self.epsilons)
        self.losses = checkpoint.get('losses', self.losses)
        self.episode_counter = checkpoint.get('episode', 0)
        self.timestamp = checkpoint.get('timestamp', self.timestamp)
        
        print(f"✅ Loaded checkpoint from episode {self.episode_counter}")
        return True

    def close(self):
        for env in self.envs.values():
            try:
                env.close()
            except:
                pass
        self.envs.clear()
        print("🔒 All environments closed")