# play_as_agent.py (modified version - only the config loading part)
#!/usr/bin/env python3
"""
Play manually and see exactly what reward the agent would receive at each step.
Perfect for verifying that reward functions work correctly.

Controls:
- Arrows: Move
- Z: Jump/Main action
- X: Run/Attack
- C: Special action
- SPACE: START
- ESC/Q: Exit
- R: Restart episode
- I: Show detailed info
- 1/2/3: Change reward phase
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

try:
    import stable_retro as retro
except ImportError:
    import retro

import numpy as np
import pygame
import yaml
from pathlib import Path
from datetime import datetime

# Import reward functions
from src.core.reward_functions import get_game_reward
from src.core.game_wrappers import SimpleRetroWrapper


def load_game_configs_from_yaml(yaml_path: str = None):
    """Load game configurations from platformer.yaml."""
    if yaml_path is None:
        possible_paths = [
            Path(__file__).parent.parent.parent / 'config' / 'categories' / 'platformer.yaml',
            Path(__file__).parent.parent.parent / 'config' / 'platformer.yaml',
            Path('config/categories/platformer.yaml'),
            Path('platformer.yaml'),
        ]
        for path in possible_paths:
            if path.exists():
                yaml_path = str(path)
                break
    
    if not yaml_path or not os.path.exists(yaml_path):
        print(f"⚠️ YAML config not found, using hardcoded configs")
        return None
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    game_configs = {}
    
    for game in config.get('training_games', []):
        if isinstance(game, dict):
            game_name = game['name']
            game_type = game.get('game_type', 'sonic')
            button_count = game.get('button_count', 12)
            
            # Determine button_names according to console
            if 'Genesis' in game_name or 'Sonic' in game_name:
                button_names = ['B', 'A', 'MODE', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z']
            elif 'Snes' in game_name or 'Mario' in game_name or 'Castlevania' in game_name:
                button_names = ['B', 'Y', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A', 'X', 'L', 'R']
            elif 'Nes' in game_name or 'MegaMan' in game_name:
                button_names = ['B', 'A', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'JUMP']
            else:
                button_names = [f'Button_{i}' for i in range(button_count)]
            
            # Default key mapping (universal)
            key_mapping = {
                pygame.K_LEFT: 'LEFT',
                pygame.K_RIGHT: 'RIGHT',
                pygame.K_UP: 'UP',
                pygame.K_DOWN: 'DOWN',
                pygame.K_z: 'A' if 'Snes' in game_name else 'B',  # A on SNES, B on Genesis
                pygame.K_x: 'X' if 'Snes' in game_name else ('JUMP' if 'Nes' in game_name else 'A'),
                pygame.K_c: 'Y' if 'Snes' in game_name else 'C',
                pygame.K_SPACE: 'START',
            }
            
            # Info keys according to game_type
            if game_type == 'sonic':
                info_keys = ['x', 'y', 'score', 'rings', 'lives', 'act']
            elif game_type == 'mario':
                info_keys = ['x', 'y', 'coins', 'score', 'lives']
            elif game_type == 'megaman':
                info_keys = ['x', 'y', 'health', 'boss_health', 'lives', 'score']
            elif game_type == 'castlevania':
                info_keys = ['x', 'y', 'health', 'boss_health', 'lives', 'score']
            else:
                info_keys = ['x', 'y', 'score', 'lives']
            
            game_configs[game_name] = {
                'name': game_name.replace('-v0', '').replace('-Genesis', '').replace('-Snes', '').replace('-Nes', ''),
                'button_names': button_names,
                'key_mapping': key_mapping,
                'game_type': game_type,
                'info_keys': info_keys,
            }
    
    return game_configs


# Load configurations from YAML
YAML_CONFIGS = load_game_configs_from_yaml()

# Fallback to hardcoded configurations
if not YAML_CONFIGS:
    YAML_CONFIGS = {
        'SonicTheHedgehog2-Genesis-v0': {
            'name': 'Sonic The Hedgehog 2',
            'button_names': ['B', 'A', 'MODE', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z'],
            'key_mapping': {
                pygame.K_LEFT:  'LEFT',
                pygame.K_RIGHT: 'RIGHT',
                pygame.K_UP:    'UP',
                pygame.K_DOWN:  'DOWN',
                pygame.K_z:     'B',
                pygame.K_x:     'A',
                pygame.K_c:     'C',
                pygame.K_SPACE: 'START',
            },
            'game_type': 'sonic',
            'info_keys': ['x', 'y', 'score', 'rings', 'lives', 'act'],
        },
        'SuperMarioWorld-Snes-v0': {
            'name': 'Super Mario World',
            'button_names': ['B', 'Y', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A', 'X', 'L', 'R'],
            'key_mapping': {
                pygame.K_LEFT:  'LEFT',
                pygame.K_RIGHT: 'RIGHT',
                pygame.K_UP:    'UP',
                pygame.K_DOWN:  'DOWN',
                pygame.K_z:     'A',
                pygame.K_x:     'X',
                pygame.K_c:     'B',
                pygame.K_SPACE: 'START',
            },
            'game_type': 'mario',
            'info_keys': ['x', 'y', 'coins', 'score', 'lives'],
        },
        'MegaMan2-Nes-v0': {
            'name': 'Mega Man 2',
            'platform': 'nes',
            'button_names': ['B', 'A', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT'],
            'key_mapping': {
                pygame.K_LEFT:  'LEFT',
                pygame.K_RIGHT: 'RIGHT',
                pygame.K_UP:    'UP',
                pygame.K_DOWN:  'DOWN',
                pygame.K_z:     'A',
                pygame.K_x:     'B',
                pygame.K_c:     'SELECT',
                pygame.K_SPACE: 'START',
            },
            'death_source': 'ram',
            'death_ram_addr': 0x00A8,
            'death_ram_alt': 0x06C0,
            'level_complete_source': 'ram',
            'level_complete_ram_addr': 0x06C1,
            'info_keys': ['x', 'y', 'health', 'boss_health', 'lives', 'score'],
            'x_absolute': True,
            'x_track_screens': True,
        },
    }


# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
CYAN = (0, 255, 255)
ORANGE = (255, 165, 0)
DARK_BG = (20, 20, 30)
GRAY = (150, 150, 150)
MAGENTA = (255, 0, 255)


class RewardTester:
    """Manual gameplay with real-time reward visualization."""
    
    def __init__(self, game_name, reward_phase='training'):
        self.game_name = game_name
        self.config = YAML_CONFIGS.get(game_name, list(YAML_CONFIGS.values())[0])
        self.reward_phase = reward_phase
        
        print(f"\n{'='*70}")
        print(f"🎮 REWARD TESTER: {self.config['name']}")
        print(f"   Reward phase: {reward_phase}")
        print(f"{'='*70}")
        
        # Get reward function
        self.reward_fn = get_game_reward(game_name, reward_phase)
        
        # Create environment with SimpleRetroWrapper for death/level detection
        print(f"\n🕹️ Creating environment...")
        try:
            base_env = retro.make(
                game=game_name,
                state=retro.State.DEFAULT,
                scenario='scenario',
                render_mode='rgb_array'
            )
        except:
            base_env = retro.make(
                game=game_name.replace('-v0', ''),
                state=retro.State.DEFAULT,
                scenario='scenario',
                render_mode='rgb_array'
            )
        
        # Wrap with SimpleRetroWrapper to detect death and level completion
        self.env = SimpleRetroWrapper(
            base_env,
            max_steps=10000,
            detect_death=True,
            detect_level_complete=True,
            game_type=self.config['game_type'],
        )
        
        print(f"✅ Environment created")
        print(f"   Action space: {self.env.action_space}")
        
        self.button_to_index = {name: i for i, name in enumerate(self.config['button_names'])}
        
        pygame.init()
        
        self.env.reset()
        for _ in range(60):
            self.env.step(np.zeros(len(self.config['button_names']), dtype=np.int8))
        
        frame = self.env.render() if hasattr(self.env, 'render') else np.zeros((224, 256, 3), dtype=np.uint8)
        self.orig_height, self.orig_width = frame.shape[:2]
        
        SCALE = 3
        self.game_width = self.orig_width * SCALE
        self.game_height = self.orig_height * SCALE
        self.info_panel_width = 480
        self.screen_width = self.game_width + self.info_panel_width
        self.screen_height = self.game_height
        
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption(f"Reward Tester: {self.config['name']} | ESC=Quit R=Reset")
        self.clock = pygame.time.Clock()
        
        self.font_tiny = pygame.font.Font(None, 14)
        self.font_small = pygame.font.Font(None, 17)
        self.font_normal = pygame.font.Font(None, 21)
        self.font_big = pygame.font.Font(None, 28)
        self.font_title = pygame.font.Font(None, 32)
        
        self.reset()
        
        print(f"\n✅ Ready to play!")
        print(f"   Controls: Arrows + Z/X/C + SPACE")
        print(f"   R = Restart | I = Info | 1/2/3 = Change reward phase")
        print(f"   Look at the right panel to see rewards in real time")
        print()
    
    def reset(self):
        self.env.reset()
        for _ in range(60):
            self.env.step(np.zeros(len(self.config['button_names']), dtype=np.int8))
        
        self.step = 0
        self.buttons_pressed = set()
        self.current_action = np.zeros(len(self.config['button_names']), dtype=np.int8)
        self.episode_over = False
        self.episode_result = None
        
        self.prev_info = {}
        self.steps_stuck = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.last_reward_breakdown = {}
        self.reward_history = []  # Last 100 rewards
        
        self.current_info = {}
    
    def run(self):
        running = True
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        self.reset()
                    elif event.key == pygame.K_i:
                        print(f"\n🔍 INFO (Step {self.step}):")
                        print(f"   Info: {self.current_info}")
                        print(f"   Total reward: {self.total_reward:.2f}")
                        print(f"   Last reward: {self.last_reward:.2f}")
                        print(f"   Steps stuck: {self.steps_stuck}")
                    elif event.key == pygame.K_1:
                        self.reward_phase = 'exploration'
                        self.reward_fn = get_game_reward(self.game_name, 'exploration')
                        print(f"\n🔄 Phase: EXPLORATION")
                    elif event.key == pygame.K_2:
                        self.reward_phase = 'training'
                        self.reward_fn = get_game_reward(self.game_name, 'training')
                        print(f"\n🔄 Phase: TRAINING")
                    elif event.key == pygame.K_3:
                        self.reward_phase = 'aggressive'
                        self.reward_fn = get_game_reward(self.game_name, 'aggressive')
                        print(f"\n🔄 Phase: AGGRESSIVE")
            
            if not running:
                break
            
            if self.episode_over:
                self._render_result()
                pygame.display.flip()
                pygame.time.wait(3000)
                self.reset()
                continue
            
            # Read keys
            keys = pygame.key.get_pressed()
            self.buttons_pressed.clear()
            
            for key, button in self.config['key_mapping'].items():
                if keys[key]:
                    self.buttons_pressed.add(button)
            
            # Build action
            self.current_action = np.zeros(len(self.config['button_names']), dtype=np.int8)
            for btn in self.buttons_pressed:
                if btn in self.button_to_index:
                    self.current_action[self.button_to_index[btn]] = 1
            
            # Determine universal action ID
            action_id = self._get_universal_action_id()
            
            # Execute step
            obs, env_reward, terminated, truncated, info = self.env.step(self.current_action)
            
            # Update info
            if isinstance(info, dict):
                self.current_info = info
            
            # Update stuck counter
            if isinstance(info, dict) and self.prev_info:
                info_rel = {k: v for k, v in info.items() if k in ['x', 'y', 'score', 'lives', 'rings', 'coins']}
                prev_rel = {k: v for k, v in self.prev_info.items() if k in ['x', 'y', 'score', 'lives', 'rings', 'coins']}
                if info_rel == prev_rel:
                    self.steps_stuck += 1
                else:
                    self.steps_stuck = 0
            
            # Calculate reward
            self.last_reward = self.reward_fn(
                env_reward=env_reward,
                info=info if isinstance(info, dict) else {},
                prev_info=self.prev_info,
                steps_stuck=self.steps_stuck,
                stuck_threshold=20,
                action=action_id,
            )
            
            self.total_reward += self.last_reward
            self.reward_history.append(self.last_reward)
            if len(self.reward_history) > 100:
                self.reward_history.pop(0)
            
            # Save previous info
            if isinstance(info, dict):
                self.prev_info = info.copy()
            
            # Check death/level completion
            if isinstance(info, dict):
                if info.get('death', False):
                    self.episode_over = True
                    self.episode_result = ('death', '💀 DEATH')
                elif info.get('level_completed', False):
                    self.episode_over = True
                    self.episode_result = ('complete', '🏁 LEVEL COMPLETED')
            
            self.step += 1
            
            # Render
            frame = self.env.render() if hasattr(self.env, 'render') else np.zeros((self.orig_height, self.orig_width, 3), dtype=np.uint8)
            if frame is not None:
                self._render_frame(frame, action_id)
            
            self.clock.tick(60)
            
            if self.step >= 10000:
                self.episode_over = True
                self.episode_result = ('timeout', '⏰ TIMEOUT')
        
        self.env.close()
        pygame.quit()
        print(f"\n📊 Total accumulated reward: {self.total_reward:.2f}")
        print("✅ Test finished")
    
    def _get_universal_action_id(self):
        """Converts pressed buttons to a universal action ID."""
        # Look for action mapping
        action_array = self.current_action.tolist()
        
        # Known mappings
        if 'Sonic' in self.game_name:
            mapping = {
                tuple([0,0,0,0,0,0,0,0,0,0,0,0]): 0,   # NOOP
                tuple([0,0,0,0,0,0,1,0,0,0,0,0]): 1,   # LEFT
                tuple([0,0,0,0,0,0,0,1,0,0,0,0]): 2,   # RIGHT
                tuple([1,0,0,0,0,0,0,0,0,0,0,0]): 3,   # JUMP (B)
                tuple([1,0,0,0,0,0,1,0,0,0,0,0]): 4,   # LEFT_JUMP
                tuple([1,0,0,0,0,0,0,1,0,0,0,0]): 5,   # RIGHT_JUMP
                tuple([0,0,0,0,0,1,0,0,0,0,0,0]): 6,   # DOWN
                tuple([0,0,0,0,1,0,0,0,0,0,0,0]): 7,   # UP
                tuple([0,1,0,0,0,1,0,0,0,0,0,0]): 8,   # ATTACK (A+DOWN)
                tuple([0,1,0,0,0,1,1,0,0,0,0,0]): 9,   # LEFT_ATTACK
                tuple([0,1,0,0,0,1,0,1,0,0,0,0]): 10,  # RIGHT_ATTACK
                tuple([0,1,0,0,0,0,1,0,0,0,0,0]): 11,  # LEFT_JUMP_ATTACK
                tuple([0,1,0,0,0,0,0,1,0,0,0,0]): 12,  # RIGHT_JUMP_ATTACK
            }
        elif 'Mario' in self.game_name:
            mapping = {
                tuple([0,0,0,0,0,0,0,0,0,0,0,0]): 0,   # NOOP
                tuple([0,0,0,0,0,0,1,0,0,0,0,0]): 1,   # LEFT
                tuple([0,0,0,0,0,0,0,1,0,0,0,0]): 2,   # RIGHT
                tuple([0,0,0,0,0,0,0,0,1,0,0,0]): 3,   # JUMP (A)
                tuple([0,0,0,0,0,0,1,0,1,0,0,0]): 4,   # LEFT_JUMP
                tuple([0,0,0,0,0,0,0,1,1,0,0,0]): 5,   # RIGHT_JUMP
                tuple([0,0,0,0,0,1,0,0,0,0,0,0]): 6,   # DOWN
                tuple([0,0,0,0,1,0,0,0,0,0,0,0]): 7,   # UP
                tuple([0,0,0,0,0,0,0,0,0,1,0,0]): 8,   # ATTACK (X)
                tuple([0,0,0,0,0,0,1,0,0,1,0,0]): 9,   # LEFT_ATTACK
                tuple([0,0,0,0,0,0,0,1,0,1,0,0]): 10,  # RIGHT_ATTACK
                tuple([0,0,0,0,0,0,1,0,1,1,0,0]): 11,  # LEFT_JUMP_ATTACK
                tuple([0,0,0,0,0,0,0,1,1,1,0,0]): 12,  # RIGHT_JUMP_ATTACK
            }
        else:
            mapping = {}
        
        return mapping.get(tuple(action_array), 0)
    
    def _render_frame(self, frame, action_id):
        """Renders the frame with reward panel."""
        frame_surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        frame_surf = pygame.transform.scale(frame_surf, (self.game_width, self.game_height))
        
        self.screen.fill(BLACK)
        self.screen.blit(frame_surf, (0, 0))
        
        # Right panel
        panel_x = self.game_width
        panel_w = self.info_panel_width
        panel_rect = pygame.Rect(panel_x, 0, panel_w, self.game_height)
        pygame.draw.rect(self.screen, DARK_BG, panel_rect)
        pygame.draw.line(self.screen, GRAY, (panel_x, 0), (panel_x, self.game_height), 2)
        
        y = 8
        
        # Title
        title = self.font_title.render(f"🎮 {self.config['name']}", True, YELLOW)
        self.screen.blit(title, (panel_x + 8, y))
        y += 30
        
        # Phase
        phase_text = self.font_small.render(f"Phase: {self.reward_phase.upper()}", True, CYAN)
        self.screen.blit(phase_text, (panel_x + 8, y))
        y += 20
        
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + panel_w - 5, y), 1)
        y += 8
        
        # Game info
        info_items = [("Step", f"{self.step}")]
        for key in self.config['info_keys']:
            if key in self.current_info:
                val = self.current_info[key]
                color = WHITE
                if key == 'lives' and isinstance(val, (int, float)) and val <= 1:
                    color = RED
                elif key == 'rings' and isinstance(val, (int, float)) and val == 0:
                    color = ORANGE
                info_items.append((key.capitalize(), str(val)))
        
        for label, value in info_items:
            text_label = self.font_small.render(f"{label}:", True, GRAY)
            text_value = self.font_small.render(value, True, WHITE)
            self.screen.blit(text_label, (panel_x + 8, y))
            self.screen.blit(text_value, (panel_x + 120, y))
            y += 19
        
        y += 5
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + panel_w - 5, y), 1)
        y += 8
        
        # TOTAL reward
        total_label = self.font_big.render("TOTAL:", True, WHITE)
        self.screen.blit(total_label, (panel_x + 8, y))
        
        total_color = GREEN if self.total_reward > 0 else (RED if self.total_reward < 0 else WHITE)
        total_value = self.font_big.render(f"{self.total_reward:+.2f}", True, total_color)
        self.screen.blit(total_value, (panel_x + 120, y))
        y += 30
        
        # Last reward
        last_label = self.font_normal.render("Last reward:", True, GRAY)
        self.screen.blit(last_label, (panel_x + 8, y))
        
        last_color = GREEN if self.last_reward > 0 else (RED if self.last_reward < 0 else WHITE)
        last_value = self.font_normal.render(f"{self.last_reward:+.4f}", True, last_color)
        self.screen.blit(last_value, (panel_x + 180, y))
        y += 22
        
        # Visual reward indicator
        bar_width = panel_w - 20
        bar_height = 12
        bar_x = panel_x + 10
        
        # Scale from -5 to +5
        reward_clamped = max(-5, min(5, self.last_reward))
        bar_fill = int((reward_clamped + 5) / 10 * bar_width)
        
        pygame.draw.rect(self.screen, (80, 80, 80), (bar_x, y, bar_width, bar_height))
        if bar_fill > bar_width // 2:
            bar_color = GREEN
        else:
            bar_color = RED
        pygame.draw.rect(self.screen, bar_color, (bar_x, y, bar_fill, bar_height))
        pygame.draw.rect(self.screen, WHITE, (bar_x, y, bar_width, bar_height), 1)
        
        # Center line
        mid_x = bar_x + bar_width // 2
        pygame.draw.line(self.screen, WHITE, (mid_x, y - 2), (mid_x, y + bar_height + 2), 1)
        
        y += bar_height + 5
        self.screen.blit(self.font_tiny.render("-5", True, GRAY), (bar_x, y))
        self.screen.blit(self.font_tiny.render("0", True, GRAY), (mid_x - 5, y))
        self.screen.blit(self.font_tiny.render("+5", True, GRAY), (bar_x + bar_width - 20, y))
        y += 15
        
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + panel_w - 5, y), 1)
        y += 8
        
        # Reward history (mini-chart)
        hist_label = self.font_small.render("History (last 100):", True, GRAY)
        self.screen.blit(hist_label, (panel_x + 8, y))
        y += 18
        
        if self.reward_history:
            hist_width = panel_w - 20
            hist_height = 50
            hist_x = panel_x + 10
            
            pygame.draw.rect(self.screen, (40, 40, 40), (hist_x, y, hist_width, hist_height))
            
            max_abs = max(1.0, max(abs(r) for r in self.reward_history[-100:]))
            
            for i in range(len(self.reward_history) - 1):
                if i >= hist_width:
                    break
                r1 = self.reward_history[-(i+2)] if i+2 <= len(self.reward_history) else 0
                r2 = self.reward_history[-(i+1)]
                
                y1 = y + hist_height // 2 - int(r1 / max_abs * hist_height // 2)
                y2 = y + hist_height // 2 - int(r2 / max_abs * hist_height // 2)
                x1 = hist_x + hist_width - i - 1
                x2 = hist_x + hist_width - i
                
                color = GREEN if r2 > 0 else RED
                pygame.draw.line(self.screen, color, (x1, y1), (x2, y2), 1)
            
            pygame.draw.rect(self.screen, GRAY, (hist_x, y, hist_width, hist_height), 1)
            # Zero line
            zero_y = y + hist_height // 2
            pygame.draw.line(self.screen, (100, 100, 100), (hist_x, zero_y), (hist_x + hist_width, zero_y), 1)
            
            y += hist_height + 5
        
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + panel_w - 5, y), 1)
        y += 8
        
        # Current action + buttons
        action_names = {
            0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP",
            5: "R_JMP", 6: "DOWN", 7: "UP", 8: "ATTACK", 
            9: "L_ATK", 10: "R_ATK", 11: "L_JMP_ATK", 12: "R_JMP_ATK"
        }
        action_text = f"Action: {action_id} ({action_names.get(action_id, '?')})"
        self.screen.blit(self.font_small.render(action_text, True, CYAN), (panel_x + 8, y))
        y += 18
        
        btn_text = f"Buttons: {sorted(self.buttons_pressed) if self.buttons_pressed else 'None'}"
        self.screen.blit(self.font_small.render(btn_text, True, GREEN if self.buttons_pressed else GRAY), (panel_x + 8, y))
        y += 20
        
        # Controls
        controls = [
            "1/2/3 = Change phase",
            "R = Restart | I = Info",
            "ESC = Exit",
        ]
        for ctrl in controls:
            self.screen.blit(self.font_tiny.render(ctrl, True, (120, 120, 120)), (panel_x + 15, y))
            y += 14
        
        # Stuck indicator
        if self.steps_stuck > 10:
            stuck_text = f"⚠️ Stuck: {self.steps_stuck} steps"
            self.screen.blit(self.font_small.render(stuck_text, True, ORANGE), (panel_x + 8, y))
        
        pygame.display.flip()
    
    def _render_result(self):
        """Displays the episode result."""
        self.screen.fill(BLACK)
        
        if self.episode_result:
            result_type, result_msg = self.episode_result
            
            colors = {'death': RED, 'complete': GREEN, 'timeout': YELLOW}
            color = colors.get(result_type, WHITE)
            
            title = self.font_title.render(result_msg, True, color)
            self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, self.screen_height // 2 - 60))
            
            reward_text = f"Total reward: {self.total_reward:+.2f}"
            reward_surf = self.font_big.render(reward_text, True, WHITE)
            self.screen.blit(reward_surf, (self.screen_width // 2 - reward_surf.get_width() // 2, self.screen_height // 2 - 15))
            
            steps_text = f"Steps: {self.step}"
            steps_surf = self.font_normal.render(steps_text, True, GRAY)
            self.screen.blit(steps_surf, (self.screen_width // 2 - steps_surf.get_width() // 2, self.screen_height // 2 + 25))
            
            restart_text = "Restarting in 3 seconds..."
            restart_surf = self.font_small.render(restart_text, True, GRAY)
            self.screen.blit(restart_surf, (self.screen_width // 2 - restart_surf.get_width() // 2, self.screen_height // 2 + 55))


def main():
    print("🎮 REWARD TESTER - Play and see rewards")
    print("=" * 60)
    
    games = list(YAML_CONFIGS.keys())
    for i, game in enumerate(games, 1):
        print(f"  {i}. {YAML_CONFIGS[game]['name']} ({game})")
    
    try:
        choice = input(f"\nChoose game (1-{len(games)}): ").strip()
        game_idx = int(choice) - 1
        
        if 0 <= game_idx < len(games):
            game_name = games[game_idx]
            
            print("\nReward phase:")
            print("  1. Exploration (gentle)")
            print("  2. Training (normal)")
            print("  3. Aggressive (speedrun)")
            phase_choice = input("Choose (1-3, default=2): ").strip()
            phases = {'1': 'exploration', '2': 'training', '3': 'aggressive'}
            phase = phases.get(phase_choice, 'training')
            
            tester = RewardTester(game_name, phase)
            tester.run()
        else:
            print("Invalid option")
    except ValueError:
        print("Invalid input")
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted")


if __name__ == '__main__':
    main()