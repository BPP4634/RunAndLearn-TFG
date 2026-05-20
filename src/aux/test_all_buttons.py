# test_all_buttons.py (modified version - reads from YAML)
#!/usr/bin/env python3
"""Test every possible button and button combination in a game.
Loads configuration from platformer.yaml."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import retro
import numpy as np
import time
import cv2
import yaml
from itertools import combinations
from pathlib import Path


def load_game_info_from_yaml(yaml_path: str = None):
    """Load game information from platformer.yaml."""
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
        print(f"⚠️ YAML config not found, using default button counts")
        return {}
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    game_info = {}
    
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
                button_names = ['B', 'A', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'EXTRA']
            else:
                button_names = [f'Button_{i}' for i in range(button_count)]
            
            game_info[game_name] = {
                'button_count': button_count,
                'button_names': button_names[:button_count],
                'game_type': game_type,
            }
    
    return game_info


# Load game information from YAML
GAME_INFO = load_game_info_from_yaml()


def get_button_names(game_name, num_buttons):
    """Get button names for different consoles."""
    if game_name in GAME_INFO:
        return GAME_INFO[game_name]['button_names'][:num_buttons]
    
    # Fallback to console-based names
    if "Genesis" in game_name or "Sonic" in game_name:
        base_names = ["B", "A", "MODE", "START", "UP", "DOWN", "LEFT", "RIGHT", "C", "Y", "X", "Z"]
    elif "Snes" in game_name or "Mario" in game_name:
        base_names = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]
    elif "Nes" in game_name or "MegaMan" in game_name:
        base_names = ["B", "A", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT"]
    else:
        base_names = [f"Button_{i}" for i in range(16)]
    
    # Ensure we have enough names
    while len(base_names) < num_buttons:
        base_names.append(f"Button_{len(base_names)}")
    
    return base_names[:num_buttons]


def create_action(buttons, num_buttons):
    """Create a MultiBinary action array from button indices."""
    action = [0] * num_buttons
    for btn in buttons:
        if 0 <= btn < num_buttons:
            action[btn] = 1
    return np.array(action, dtype=np.int8)


def test_single_buttons(game_name):
    """Test each button individually."""
    print(f"\n🎮 TESTING SINGLE BUTTONS: {game_name}")
    print("=" * 60)
    
    env = retro.make(game_name, render_mode='rgb_array')
    num_buttons = env.action_space.n
    button_names = get_button_names(game_name, num_buttons)
    
    print(f"   Detected {num_buttons} buttons for this game")
    print(f"   Button names: {button_names}")
    
    results = {}
    
    for button_idx in range(num_buttons):
        button_name = button_names[button_idx]
        action = create_action([button_idx], num_buttons)
        
        print(f"\n🔘 Testing button {button_idx}: {button_name}")
        print(f"   Action array: {action}")
        
        # Reset environment
        env.reset()
        time.sleep(0.5)
        
        # Get initial position if possible
        try:
            ram = env.get_ram()
            if "Sonic" in game_name:
                initial_x = ram[0x2C] if 0x2C < len(ram) else 0
            elif "Mario" in game_name:
                initial_x = ram[0x01E7] if 0x01E7 < len(ram) else 0
            else:
                initial_x = 0
        except:
            initial_x = 0
        
        # Run action for 30 steps
        for step in range(30):
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Show frame
            frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
            cv2.putText(frame, f"Button: {button_name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Step: {step}/30", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Game: {game_name.split('-')[0]}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(f"Testing: {game_name}", frame)
            
            key = cv2.waitKey(50) & 0xFF
            if key == ord('q'):
                env.close()
                cv2.destroyAllWindows()
                return results
            
            if terminated:
                print(f"   Episode ended at step {step}")
                break
        
        # Get final position
        try:
            ram = env.get_ram()
            if "Sonic" in game_name:
                final_x = ram[0x2C] if 0x2C < len(ram) else 0
            elif "Mario" in game_name:
                final_x = ram[0x01E7] if 0x01E7 < len(ram) else 0
            else:
                final_x = 0
        except:
            final_x = 0
        
        dx = final_x - initial_x
        
        # Ask user what happened
        print(f"\n   What did button {button_name} do?")
        print("   0 - Nothing/No effect")
        print("   1 - Move Right")
        print("   2 - Move Left")
        print("   3 - Jump")
        print("   4 - Duck/Crouch")
        print("   5 - Look Up")
        print("   6 - Attack/Shoot")
        print("   7 - Other (specify)")
        
        while True:
            choice = input("   Enter number (0-7): ").strip()
            if choice in ['0', '1', '2', '3', '4', '5', '6', '7']:
                effects = ['NOTHING', 'MOVE_RIGHT', 'MOVE_LEFT', 'JUMP', 'DUCK', 'LOOK_UP', 'ATTACK', 'OTHER']
                results[button_idx] = {
                    'name': button_name,
                    'effect': effects[int(choice)],
                    'dx': dx
                }
                break
            else:
                print("   Invalid input. Please enter 0-7")
        
        # Reset for next test
        env.reset()
        cv2.destroyAllWindows()
    
    env.close()
    cv2.destroyAllWindows()
    return results


def test_combinations(game_name, important_buttons):
    """Test combinations of important buttons (e.g., RIGHT + JUMP)."""
    print(f"\n🎮 TESTING BUTTON COMBINATIONS: {game_name}")
    print("=" * 60)
    
    env = retro.make(game_name, render_mode='rgb_array')
    num_buttons = env.action_space.n
    button_names = get_button_names(game_name, num_buttons)
    
    results = {}
    
    # Test combinations of 2-3 buttons
    for r in range(2, min(4, len(important_buttons) + 1)):
        for combo in combinations(important_buttons, r):
            combo_name = "+".join([button_names[btn] for btn in combo])
            action = create_action(list(combo), num_buttons)
            
            print(f"\n🔘 Testing combination: {combo_name}")
            print(f"   Buttons: {combo}")
            print(f"   Action array: {action}")
            
            env.reset()
            time.sleep(0.5)
            
            # Run for 30 steps
            for step in range(30):
                obs, reward, terminated, truncated, info = env.step(action)
                
                frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
                cv2.putText(frame, f"Combo: {combo_name}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Step: {step}/30", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow(f"Testing: {game_name}", frame)
                
                key = cv2.waitKey(50) & 0xFF
                if key == ord('q'):
                    env.close()
                    cv2.destroyAllWindows()
                    return results
                
                if terminated:
                    break
            
            # Ask user what happened
            print(f"\n   What did {combo_name} do?")
            print("   0 - Nothing")
            print("   1 - Move Right")
            print("   2 - Move Left")
            print("   3 - Jump")
            print("   4 - Jump Right")
            print("   5 - Jump Left")
            print("   6 - Attack")
            print("   7 - Attack Right")
            print("   8 - Attack Left")
            
            while True:
                choice = input("   Enter number (0-8): ").strip()
                if choice in ['0', '1', '2', '3', '4', '5', '6', '7', '8']:
                    effects = ['NOTHING', 'MOVE_RIGHT', 'MOVE_LEFT', 'JUMP', 
                              'JUMP_RIGHT', 'JUMP_LEFT', 'ATTACK', 'ATTACK_RIGHT', 'ATTACK_LEFT']
                    results[combo_name] = {
                        'buttons': combo,
                        'effect': effects[int(choice)]
                    }
                    break
                else:
                    print("   Invalid input. Please enter 0-8")
            
            env.reset()
            cv2.destroyAllWindows()
    
    env.close()
    cv2.destroyAllWindows()
    return results


def main():
    print("🔍 COMPLETE BUTTON TESTER")
    print("=" * 60)
    print("\nThis tool will help you discover what each button does in your game.")
    print("For each button/combination, watch the game window and tell me what happened.")
    
    # Select game from YAML
    if GAME_INFO:
        games = list(GAME_INFO.keys())
    else:
        games = [
            "SonicTheHedgehog2-Genesis-v0",
            "SuperMarioWorld-Snes-v0",
            "MegaMan2-Nes-v0"
        ]
    
    print("\nSelect game to test:")
    for i, game in enumerate(games):
        game_type = GAME_INFO.get(game, {}).get('game_type', 'unknown')
        print(f"  {i+1}. {game} ({game_type})")
    
    choice = input(f"\nEnter choice (1-{len(games)}): ").strip()
    
    try:
        game_idx = int(choice) - 1
        if 0 <= game_idx < len(games):
            game_name = games[game_idx]
            
            print(f"\n✅ Testing: {game_name}")
            
            # First, test all single buttons
            single_results = test_single_buttons(game_name)
            
            print("\n" + "="*60)
            print("SINGLE BUTTON RESULTS:")
            print("="*60)
            for btn_idx, data in single_results.items():
                print(f"  Button {btn_idx} ({data['name']}): {data['effect']} (dx={data['dx']})")
            
            # Identify important buttons for combinations
            important = []
            for btn_idx, data in single_results.items():
                if data['effect'] in ['MOVE_RIGHT', 'MOVE_LEFT', 'JUMP', 'ATTACK']:
                    important.append(btn_idx)
            
            if important and len(important) >= 2:
                print(f"\n🔧 Testing combinations with: {[single_results[i]['name'] for i in important]}")
                combo_results = test_combinations(game_name, important)
                
                print("\n" + "="*60)
                print("COMBINATION RESULTS:")
                print("="*60)
                for combo_name, data in combo_results.items():
                    print(f"  {combo_name}: {data['effect']}")
            else:
                print("\n⚠️ Not enough important buttons found for combination testing")
            
            print("\n" + "="*60)
            print("✅ Test complete!")
            print("Use these results to update your action mapping in config/categories/platformer.yaml")
            
        else:
            print("Invalid choice")
    except ValueError:
        print("Invalid input")
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user")
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()