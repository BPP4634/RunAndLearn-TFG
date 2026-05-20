# play_any_game.py (modified version)
#!/usr/bin/env python3
"""
Play any game manually and verify detections in real time.
It terminates automatically when the game detects death or level completion.

Controls:
- Arrows: Move
- Z: Jump
- X: Run/Attack
- C: Special action
- SPACE: START
- ESC/Q: Exit
- R: Restart episode
- I: Show detailed info/RAM
- D: Dump RAM to file for analysis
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
import json
import yaml
from datetime import datetime
from pathlib import Path


def load_game_configs_from_yaml(yaml_path: str = None):
    """Load game configurations from platformer.yaml."""
    if yaml_path is None:
        # Search in standard location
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
    
    # Extract configuration for each game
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
                pygame.K_b: 'B',
                pygame.K_SPACE: 'START',
            }
            
            # Detection configuration according to game_type
            if game_type == 'sonic':
                game_configs[game_name] = {
                    'name': game_name.replace('-v0', '').replace('-Genesis', ''),
                    'platform': 'genesis',
                    'button_names': button_names,
                    'key_mapping': key_mapping,
                    'death_source': 'info',
                    'death_info_key': 'lives',
                    'level_complete_source': 'act_increment',
                    'act_ram_addrs': [0xFE11, 0xFE10, 0xFF11],
                    'info_keys': ['x', 'y', 'score', 'rings', 'lives', 'act'],
                    'x_absolute': False,
                }
            elif game_type == 'mario':
                game_configs[game_name] = {
                    'name': 'Super Mario World',
                    'platform': 'snes',
                    'button_names': button_names,
                    'key_mapping': key_mapping,
                    'death_source': 'info',
                    'death_info_key': 'lives',
                    'level_complete_source': 'ram',
                    'level_complete_ram_addr': 0x0DAE,
                    'x_absolute': True,
                    'x_track_screens': True,
                    'info_keys': ['x', 'y', 'coins', 'score', 'lives'],
                }
            elif game_type == 'megaman':
                game_configs[game_name] = {
                    'name': 'Mega Man 2',
                    'platform': 'nes',
                    'button_names': button_names,
                    'key_mapping': key_mapping,
                    'death_source': 'ram',
                    'death_ram_addr': 0x00A8,
                    'death_ram_alt': 0x06C0,
                    'level_complete_source': 'ram',
                    'level_complete_ram_addr': 0x06C1,
                    'info_keys': ['x', 'y', 'health', 'boss_health', 'lives', 'score'],
                    'x_absolute': True,
                    'x_track_screens': True,
                }
            elif game_type == 'castlevania':
                game_configs[game_name] = {
                    'name': 'Super Castlevania IV',
                    'platform': 'snes',
                    'button_names': button_names,
                    'key_mapping': key_mapping,
                    'death_source': 'info',
                    'death_info_key': 'lives',
                    'level_complete_source': 'ram',
                    'level_complete_ram_addr': 0x0DAE,
                    'boss_health_key': 'boss_health',
                    'info_keys': ['x', 'y', 'health', 'boss_health', 'lives', 'score'],
                    'x_absolute': False,
                }
    
    return game_configs


# Load configurations from YAML
GAME_CONFIGS = load_game_configs_from_yaml()

# Fallback to hardcoded configurations if YAML is not available
if not GAME_CONFIGS:
    GAME_CONFIGS = {
        'SonicTheHedgehog2-Genesis-v0': {
            'name': 'Sonic The Hedgehog 2',
            'platform': 'genesis',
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
            'death_source': 'info',
            'death_info_key': 'lives',
            'level_complete_source': 'act_increment',
            'act_ram_addrs': [0xFE11, 0xFE10, 0xFF11],
            'info_keys': ['x', 'y', 'score', 'rings', 'lives', 'act'],
            'x_absolute': False,
        },
        'SuperMarioWorld-Snes-v0': {
            'name': 'Super Mario World',
            'platform': 'snes',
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
            'death_source': 'info',
            'death_info_key': 'lives',
            'level_complete_source': 'ram',
            'level_complete_ram_addr': 0x0DAE,
            'x_absolute': True,
            'x_track_screens': True,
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


BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
CYAN = (0, 255, 255)
ORANGE = (255, 165, 0)
DARK_BG = (20, 20, 30)
GRAY = (150, 150, 150)


class GameTester:
    
    def __init__(self, game_name):
        self.game_name = game_name
        self.config = GAME_CONFIGS.get(game_name, list(GAME_CONFIGS.values())[0])
        
        print(f"\n{'='*70}")
        print(f"🎮 GAME TESTER: {self.config['name']}")
        print(f"{'='*70}")
        
        print(f"\n🕹️ Creating environment: {game_name}")
        try:
            self.env = retro.make(
                game=game_name,
                state=retro.State.DEFAULT,
                scenario='scenario',
                render_mode='rgb_array'
            )
        except:
            self.env = retro.make(
                game=game_name.replace('-v0', ''),
                state=retro.State.DEFAULT,
                scenario='scenario',
                render_mode='rgb_array'
            )
        print(f"✅ Environment created")
        print(f"   Action space: {self.env.action_space}")
        print(f"   Button names: {self.config['button_names']}")
        
        self.button_to_index = {name: i for i, name in enumerate(self.config['button_names'])}
        
        pygame.init()
        
        self.env.reset()
        for _ in range(60):
            self.env.step(np.zeros(len(self.config['button_names']), dtype=np.int8))
        
        frame = self.env.render()
        self.orig_height, self.orig_width = frame.shape[:2]
        
        SCALE = 3
        self.game_width = self.orig_width * SCALE
        self.game_height = self.orig_height * SCALE
        self.info_panel_width = 450
        self.screen_width = self.game_width + self.info_panel_width
        self.screen_height = self.game_height
        
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption(f"Testing: {self.config['name']} | Arrows+Z/X/C | ESC=Quit R=Reset")
        self.clock = pygame.time.Clock()
        
        self.font_small = pygame.font.Font(None, 16)
        self.font_normal = pygame.font.Font(None, 20)
        self.font_big = pygame.font.Font(None, 26)
        self.font_title = pygame.font.Font(None, 30)
        
        self.reset()
        
        self.last_msg = ""
        self.last_msg_time = 0
        
        print(f"\n✅ Ready to play!")
        print(f"   D = Dump RAM | I = Info | R = Restart | ESC = Exit\n")
    
    def reset(self):
        self.env.reset()
        for _ in range(60):
            self.env.step(np.zeros(len(self.config['button_names']), dtype=np.int8))
        
        self.step = 0
        self.buttons_pressed = set()
        self.current_action = np.zeros(len(self.config['button_names']), dtype=np.int8)
        self.episode_over = False
        self.episode_result = None
        
        self.prev_lives_info = None
        self.prev_lives_ram = None
        self.prev_health_ram = None
        self.prev_act_values = {}
        self.prev_boss_health = None
        self.fade_history = []
        
        self.mario_screen_count = 0
        self.mario_prev_x = 0
        self.mario_absolute_x = 0
        
        self.megaman_screen_count = 0
        self.megaman_prev_x = 0
        self.megaman_absolute_x = 0
        
        self.current_info = {}
        self.ram_debug = {}
        
        # Button counters
        self.button_counts = {name: 0 for name in self.config['button_names']}
        self.action_counts = {}
    
    def _get_ram(self):
        unwrapped = self.env
        for _ in range(10):
            if hasattr(unwrapped, 'get_ram'):
                return unwrapped.get_ram()
            if hasattr(unwrapped, 'env'):
                unwrapped = unwrapped.env
            else:
                break
        return None
    
    def _read_ram_value(self, addr):
        ram = self._get_ram()
        if ram is not None and len(ram) > addr:
            return int(ram[addr])
        return None
    
    def _get_absolute_x_mario(self):
        if 'x' not in self.current_info:
            return 0
        
        try:
            current_x = int(float(self.current_info['x']))
        except (TypeError, ValueError):
            return 0
        
        if self.mario_prev_x > 200 and current_x < 50:
            self.mario_screen_count += 1
        
        self.mario_prev_x = current_x
        return (self.mario_screen_count * 256) + current_x
    
    
    def _get_absolute_x_megaman(self):
        if 'x' not in self.current_info:
            return 0
        
        try:
            current_x = int(float(self.current_info['x']))
        except (TypeError, ValueError):
            return 0
        
        if self.megaman_prev_x > 200 and current_x < 50:
            self.megaman_screen_count += 1
        
        self.megaman_prev_x = current_x
        return (self.megaman_screen_count * 256) + current_x

    
    def _check_death(self):
        if self.step < 60:
            return False, None
        
        source = self.config['death_source']
        
        if source == 'info':
            key = self.config['death_info_key']
            if key in self.current_info:
                try:
                    current = int(float(self.current_info[key]))
                    if self.prev_lives_info is not None and current < self.prev_lives_info:
                        return True, f"info['{key}']: {self.prev_lives_info}→{current}"
                    self.prev_lives_info = current
                except (TypeError, ValueError):
                    pass
        
        elif source == 'ram':
            addr = self.config.get('death_ram_addr')
            if addr:
                current = self._read_ram_value(addr)
                if current is not None and self.prev_lives_ram is not None:
                    if current < self.prev_lives_ram and self.prev_lives_ram > 0:
                        return True, f"RAM[0x{addr:04X}]: {self.prev_lives_ram}→{current}"
                self.prev_lives_ram = current
            
            alt_addr = self.config.get('death_ram_alt')
            if alt_addr:
                current_health = self._read_ram_value(alt_addr)
                if current_health is not None and self.prev_health_ram is not None:
                    if current_health == 0 and self.prev_health_ram > 0:
                        return True, f"RAM[0x{alt_addr:04X}] Health=0"
                self.prev_health_ram = current_health
        
        return False, None
    
    def _check_level_complete(self):
        if self.step < 120:
            return False, None
        
        source = self.config['level_complete_source']
        ram = self._get_ram()
        
        if source == 'ram':
            addr = self.config.get('level_complete_ram_addr')
            if addr == 0x0DAE:
                fade = self._read_ram_value(addr)
                if fade is not None:
                    self.fade_history.append(fade)
                    if len(self.fade_history) > 30:
                        self.fade_history.pop(0)
                    if len(self.fade_history) >= 10:
                        recent_max = max(self.fade_history[-10:])
                        if recent_max >= 10 and fade <= 3:
                            return True, f"Fade (max={recent_max}, now={fade})"
            
            elif addr == 0x06C1:
                boss_hp = self._read_ram_value(addr)
                if boss_hp is not None and self.prev_boss_health is not None:
                    if boss_hp == 0 and self.prev_boss_health > 0:
                        return True, f"Boss HP=0"
                self.prev_boss_health = boss_hp
        
        elif source == 'act_increment':
            addrs = self.config.get('act_ram_addrs', [])
            for addr in addrs:
                val = self._read_ram_value(addr)
                if val is not None:
                    if addr not in self.prev_act_values:
                        self.prev_act_values[addr] = val
                    else:
                        prev = self.prev_act_values[addr]
                        if val > prev:
                            self.prev_act_values[addr] = val
                            return True, f"Act RAM[0x{addr:04X}]: {prev}→{val}"
                        self.prev_act_values[addr] = val
        
        return False, None
    
    def _update_info(self, info):
        if isinstance(info, dict):
            self.current_info = info
        
        if self.config.get('x_track_screens', False):
            if 'Mario' in self.game_name:
                self.mario_absolute_x = self._get_absolute_x_mario()
            else:
                self.megaman_absolute_x = self._get_absolute_x_megaman()
        
        ram = self._get_ram()
        if ram is not None:
            self.ram_debug = {}
            
            if 'Sonic' in self.game_name:
                for addr in [0xFE11, 0xFE10, 0xFF11, 0xFE12]:
                    if len(ram) > addr:
                        self.ram_debug[f'{addr:04X}'] = int(ram[addr])
            
            elif 'Mario' in self.game_name:
                for addr in [0x0DAE, 0x0094, 0x00D1, 0x0071]:
                    if len(ram) > addr:
                        self.ram_debug[f'{addr:04X}'] = int(ram[addr])
                self.ram_debug['Screen'] = self.mario_screen_count
                self.ram_debug['Abs_X'] = self.mario_absolute_x
            
            elif 'MegaMan' in self.game_name:
                for addr in [0x00A8, 0x0460, 0x06C0, 0x06C1]:
                    if len(ram) > addr:
                        self.ram_debug[f'{addr:04X}'] = int(ram[addr])
                self.ram_debug['Screen'] = self.megaman_screen_count
                self.ram_debug['Abs_X'] = self.megaman_absolute_x
    
    def _print_button_summary(self):
        """Displays a summary of pressed buttons at the end."""
        print(f"\n{'='*70}")
        print(f"📊 BUTTON SUMMARY - {self.config['name']}")
        print(f"{'='*70}")
        print(f"  Total steps: {self.step}")
        print()
        
        # Individual buttons
        print(f"  🎮 INDIVIDUAL BUTTONS:")
        total_presses = sum(self.button_counts.values())
        for name, count in sorted(self.button_counts.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                pct = count / max(1, total_presses) * 100
                bar = "█" * int(pct / 2)
                print(f"     {name:8s}: {count:6d} ({pct:5.1f}%) {bar}")
        
        print()
        
        # Combined actions (top 15)
        print(f"  🎯 COMBINED ACTIONS (top 15):")
        sorted_actions = sorted(self.action_counts.items(), key=lambda x: x[1], reverse=True)[:15]
        for action, count in sorted_actions:
            pct = count / max(1, self.step) * 100
            bar = "█" * int(pct / 2)
            print(f"     {action:20s}: {count:6d} ({pct:5.1f}%) {bar}")
        
        print(f"{'='*70}\n")
    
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
                        self._print_button_summary()
                        self.reset()
                        self.last_msg = "🔄 Restarted!"
                        self.last_msg_time = pygame.time.get_ticks()
                    elif event.key == pygame.K_i:
                        print(f"\n🔍 INFO (Step {self.step}):")
                        print(f"   Info: {self.current_info}")
                        print(f"   RAM debug: {self.ram_debug}")
                        print(f"   Buttons: {self.buttons_pressed}")
                        if self.config.get('x_track_screens', False):
                            if self.config.get('x_track_screens', False):
                                if 'Mario' in self.game_name:
                                    print(f"   Mario Screen: {self.mario_screen_count}, Abs_X: {self.mario_absolute_x}")
                                else:
                                    print(f"   Megaman Screen: {self.megaman_screen_count}, Abs_X: {self.megaman_absolute_x}")
            
            if not running:
                break
            
            if self.episode_over:
                self._print_button_summary()
                self._render_result()
                pygame.display.flip()
                pygame.time.wait(3000)
                self.reset()
                continue
            
            keys = pygame.key.get_pressed()
            self.buttons_pressed.clear()
            
            for key, button in self.config['key_mapping'].items():
                if keys[key]:
                    self.buttons_pressed.add(button)
            
            self.current_action = np.zeros(len(self.config['button_names']), dtype=np.int8)
            for btn in self.buttons_pressed:
                if btn in self.button_to_index:
                    self.current_action[self.button_to_index[btn]] = 1
            
            # Count individual buttons
            for i, pressed in enumerate(self.current_action):
                if pressed:
                    btn_name = self.config['button_names'][i]
                    self.button_counts[btn_name] += 1
            
            # Count combined action
            action_key = "+".join(sorted(self.buttons_pressed)) if self.buttons_pressed else "NOOP"
            self.action_counts[action_key] = self.action_counts.get(action_key, 0) + 1
            
            obs, reward, terminated, truncated, info = self.env.step(self.current_action)
            
            self._update_info(info)
            
            if not self.episode_over:
                death, death_msg = self._check_death()
                complete, complete_msg = self._check_level_complete()
                
                if death:
                    self.episode_over = True
                    self.episode_result = ('death', death_msg)
                    print(f"\n💀 DEATH: {death_msg}")
                    self.last_msg = f"💀 DEATH"
                    self.last_msg_time = pygame.time.get_ticks()
                
                elif complete:
                    self.episode_over = True
                    self.episode_result = ('complete', complete_msg)
                    print(f"\n🏁 COMPLETED: {complete_msg}")
                    self.last_msg = f"🏁 COMPLETED"
                    self.last_msg_time = pygame.time.get_ticks()
            
            self.step += 1
            
            frame = self.env.render()
            if frame is not None:
                self._render_frame(frame)
            
            self.clock.tick(60)
            
            if self.step >= 15000:
                self.episode_over = True
                self.episode_result = ('timeout', 'Max steps')
                print(f"\n⏰ TIMEOUT: {self.step} steps")
        
        self._print_button_summary()
        self.env.close()
        pygame.quit()
        print("\n✅ Test finished")
    
    def _render_frame(self, frame):
        frame_surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        frame_surf = pygame.transform.scale(frame_surf, (self.game_width, self.game_height))
        
        self.screen.fill(BLACK)
        self.screen.blit(frame_surf, (0, 0))
        
        panel_x = self.game_width
        panel_rect = pygame.Rect(panel_x, 0, self.info_panel_width, self.game_height)
        pygame.draw.rect(self.screen, DARK_BG, panel_rect)
        pygame.draw.line(self.screen, GRAY, (panel_x, 0), (panel_x, self.game_height), 2)
        
        y = 10
        title = self.font_title.render(f"🎮 {self.config['name']}", True, YELLOW)
        self.screen.blit(title, (panel_x + 10, y))
        y += 32
        
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + self.info_panel_width - 5, y), 1)
        y += 8
        
        info_items = [("Step", f"{self.step}")]
        
        if self.config.get('x_track_screens', False):
            if self.config.get('x_track_screens', False):
                if 'Mario' in self.game_name:
                    info_items.append(("Abs_X", f"{self.mario_absolute_x}"))
                    info_items.append(("Screen", f"{self.mario_screen_count}"))
                else:
                    info_items.append(("Abs_X", f"{self.megaman_absolute_x}"))
                    info_items.append(("Screen", f"{self.megaman_screen_count}"))
        
        for key in self.config['info_keys']:
            if key in self.current_info:
                val = self.current_info[key]
                color = WHITE
                if key == 'lives' and isinstance(val, (int, float)) and val <= 1:
                    color = RED
                elif key == 'health' and isinstance(val, (int, float)) and val < 10:
                    color = RED
                info_items.append((key.capitalize(), str(val)))
        
        for label, value in info_items:
            text_label = self.font_small.render(f"{label}:", True, GRAY)
            text_value = self.font_normal.render(value, True, WHITE)
            self.screen.blit(text_label, (panel_x + 10, y))
            self.screen.blit(text_value, (panel_x + 170, y))
            y += 20
        
        y += 5
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + self.info_panel_width - 5, y), 1)
        y += 8
        
        ram_label = self.font_small.render("RAM Debug:", True, ORANGE)
        self.screen.blit(ram_label, (panel_x + 10, y))
        y += 16
        
        for key, val in list(self.ram_debug.items())[:8]:
            text = self.font_small.render(f"  {key}: {val}", True, CYAN)
            self.screen.blit(text, (panel_x + 10, y))
            y += 15
        
        y += 5
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + self.info_panel_width - 5, y), 1)
        y += 8
        
        # Show top 3 combined actions on panel
        top_actions = sorted(self.action_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        if top_actions:
            actions_label = self.font_small.render("Top Actions:", True, ORANGE)
            self.screen.blit(actions_label, (panel_x + 10, y))
            y += 16
            for action, count in top_actions:
                pct = count / max(1, self.step) * 100
                text = self.font_small.render(f"  {action}: {pct:.0f}%", True, CYAN)
                self.screen.blit(text, (panel_x + 10, y))
                y += 14
        
        y += 5
        pygame.draw.line(self.screen, GRAY, (panel_x + 5, y), (panel_x + self.info_panel_width - 5, y), 1)
        y += 8
        
        btn_text = f"Btns: {sorted(self.buttons_pressed) if self.buttons_pressed else 'None'}"
        text = self.font_small.render(btn_text, True, GREEN if self.buttons_pressed else GRAY)
        self.screen.blit(text, (panel_x + 10, y))
        
        if self.last_msg and pygame.time.get_ticks() - self.last_msg_time < 4000:
            alpha = 255 - min(255, (pygame.time.get_ticks() - self.last_msg_time) // 5)
            if alpha > 0:
                msg_surf = self.font_big.render(self.last_msg, True, YELLOW)
                msg_surf.set_alpha(alpha)
                msg_x = self.screen_width // 2 - msg_surf.get_width() // 2
                self.screen.blit(msg_surf, (msg_x, self.game_height - 50))
        
        pygame.display.flip()
    
    def _render_result(self):
        self.screen.fill(BLACK)
        
        if self.episode_result:
            result_type, result_msg = self.episode_result
            titles = {'death': ('💀 DEATH DETECTED', RED),
                      'complete': ('🏁 LEVEL COMPLETED', GREEN),
                      'timeout': ('⏰ TIMEOUT', YELLOW)}
            title_text, color = titles.get(result_type, ('?', WHITE))
            
            title = self.font_title.render(title_text, True, color)
            msg = self.font_small.render(result_msg, True, WHITE)
            step_text = self.font_normal.render(f"Step: {self.step}", True, WHITE)
            
            y_center = self.screen_height // 2
            self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, y_center - 70))
            self.screen.blit(msg, (self.screen_width // 2 - msg.get_width() // 2, y_center - 30))
            self.screen.blit(step_text, (self.screen_width // 2 - step_text.get_width() // 2, y_center + 5))
            
            # Top 5 individual buttons
            y = y_center + 40
            total = sum(self.button_counts.values())
            top_buttons = sorted(self.button_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            
            for btn_name, count in top_buttons:
                if count > 0:
                    pct = count / max(1, total) * 100
                    text = self.font_small.render(f"{btn_name}: {pct:.0f}%", True, CYAN)
                    self.screen.blit(text, (self.screen_width // 2 - 50, y))
                    y += 18


def main():
    print("🎮 GAME TESTER - Detection Verification")
    print("=" * 60)
    
    games = list(GAME_CONFIGS.keys())
    for i, game in enumerate(games, 1):
        print(f"  {i}. {GAME_CONFIGS[game]['name']} ({game})")
    
    try:
        choice = input(f"\nChoose (1-{len(games)}): ").strip()
        game_idx = int(choice) - 1
        
        if 0 <= game_idx < len(games):
            tester = GameTester(games[game_idx])
            tester.run()
        else:
            print("Invalid option")
    except ValueError:
        print("Invalid input")
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted")


if __name__ == '__main__':
    main()