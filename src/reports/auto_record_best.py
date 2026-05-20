# auto_record_best.py (versión modificada)
#!/usr/bin/env python3
"""
Record multiple gameplay episodes and automatically save only level completions.
Uses the actual reward function for accurate scoring.
Now loads configuration from platformer.yaml.

Usage:
    python src/reports/auto_record_best.py \
        --model results/models/final_models/SonicTheHedgehog2_Genesis_aggressive_XXX_final.pt \
        --game SonicTheHedgehog2-Genesis-v0 \
        --episodes 50 \
        --max-steps 15000
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import numpy as np
import torch
import cv2
import yaml
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

try:
    import stable_retro as retro
except ImportError:
    import retro

from src.core.dqn_agent import DQNAgent
from src.core.game_wrappers import (
    ActionMappingWrapper,
    FramePreprocessingWrapper,
    FrameSkipWrapper,
    SimpleRetroWrapper,
)
from src.core.reward_functions import get_game_reward


def load_action_mappings_from_yaml(yaml_path: str = None):
    """Load action mappings from platformer.yaml."""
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
        print(f"⚠️ YAML config not found, using hardcoded mappings")
        return None
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    mappings = {}
    
    for game in config.get('training_games', []):
        if isinstance(game, dict):
            game_name = game['name']
            action_mapping = game.get('action_mapping', {}).get('universal_to_game', {})
            
            # Convertir los arrays de strings/ints a listas de ints
            converted_mapping = {}
            for action_id, button_combo in action_mapping.items():
                action_id = int(action_id)
                if isinstance(button_combo, list):
                    converted_mapping[action_id] = [int(b) for b in button_combo]
                else:
                    converted_mapping[action_id] = [int(button_combo)]
            
            mappings[game_name] = converted_mapping
    
    return mappings


# Cargar mappings desde YAML
YAML_MAPPINGS = load_action_mappings_from_yaml()

# Fallback a mappings hardcodeados (solo si YAML no está disponible)
if not YAML_MAPPINGS:
    print("⚠️ Using hardcoded fallback mappings for auto_record_best")
    
    SONIC_MAPPING = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT
        3:  [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # JUMP (B)
        4:  [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP (B+LEFT)
        5:  [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP (B+RIGHT)
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],    # UP
        8:  [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # ATTACK = CHARGE SPIN DASH (A+DOWN)
        9:  [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],    # LEFT_ATTACK (A+DOWN+LEFT)
        10: [0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],    # RIGHT_ATTACK (A+DOWN+RIGHT)
        11: [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT_JUMP_ATTACK
        12: [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT_JUMP_ATTACK
    }

    MARIO_MAPPING = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],    # RIGHT
        3:  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],    # JUMP = TWIRL (A)
        4:  [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],    # LEFT_JUMP (LEFT+A)
        5:  [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],    # RIGHT_JUMP (RIGHT+A)
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],    # UP
        8:  [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],    # ATTACK = RUN (X)
        9:  [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],    # LEFT_ATTACK (LEFT+X)
        10: [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0],    # RIGHT_ATTACK (RIGHT+X)
        11: [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],    # LEFT_JUMP_ATTACK
        12: [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0],    # RIGHT_JUMP_ATTACK
    }

    MEGAMAN_MAPPING = {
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

    CASTLEVANIA_MAPPING = {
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

    YAML_MAPPINGS = {
        'SonicTheHedgehog2-Genesis-v0': SONIC_MAPPING,
        'SuperMarioWorld-Snes-v0': MARIO_MAPPING,
        'MegaMan2-Nes-v0': MEGAMAN_MAPPING,
        'SuperCastlevaniaIV-Snes-v0': CASTLEVANIA_MAPPING,
    }


def get_game_config(game_name):
    """Get game-specific configuration."""
    if 'Sonic' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SonicTheHedgehog2-Genesis-v0')),
            'game_type': 'sonic',
            'name': 'Sonic The Hedgehog 2',
            'action_names': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                           6: "DOWN", 7: "UP", 8: "C_SPN", 9: "C_L_SPN", 10: "C_R_SPN", 11: "L_JPA", 12: "R_JPA"},
        }
    elif 'Mario' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SuperMarioWorld-Snes-v0')),
            'game_type': 'mario',
            'name': 'Super Mario World',
            'action_names': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "TWIRL", 4: "L_TWL", 5: "R_TWL",
                           6: "L_TW_R", 7: "R_TW_R", 8: "JUMP_B", 9: "L_RUN", 10: "R_RUN", 11: "L_TW_R", 12: "R_TW_R"},
        }
    elif 'MegaMan' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('MegaMan2-Nes-v0')),
            'game_type': 'megaman',
            'name': 'Mega Man 2',
            'action_names': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                           6: "DOWN", 7: "UP", 8: "ATK", 9: "L_ATK", 10: "R_ATK", 11: "L_JA", 12: "R_JA"},
        }
    elif 'Castlevania' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SuperCastlevaniaIV-Snes-v0')),
            'game_type': 'castlevania',
            'name': 'Super Castlevania IV',
            'action_names': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                           6: "DOWN", 7: "UP", 8: "WHIP", 9: "L_WHP", 10: "R_WHP", 11: "L_JW", 12: "R_JW"},
        }
    else:
        return {
            'mapping': YAML_MAPPINGS.get('SonicTheHedgehog2-Genesis-v0'),
            'game_type': 'sonic',
            'name': game_name,
            'action_names': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                           6: "DOWN", 7: "UP", 8: "ATK", 9: "L_ATK", 10: "R_ATK"},
        }


def load_agent(model_path, game_name, device):
    """Load trained DQN agent."""
    print(f"Loading model: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    config = get_game_config(game_name)
    n_actions = len(config['mapping'])
    
    agent = DQNAgent(
        input_shape=(4, 84, 84),
        action_spaces={game_name: n_actions},
        device=device,
    )
    
    if 'qnetwork_local' in checkpoint:
        agent.load_state_dict(checkpoint)
    elif 'agent_state_dict' in checkpoint:
        agent.load_state_dict(checkpoint['agent_state_dict'])
    else:
        # Try direct load
        agent.qnetwork_local.load_state_dict(checkpoint)
        agent.qnetwork_target.load_state_dict(checkpoint)
    
    agent.eval()
    return agent, config


def record_episodes(model_path, game_name, output_dir, num_episodes=50, 
                    max_steps=15000, fps=30, frame_skip=4, epsilon=0.01):
    """
    Record multiple episodes and save only level completions.
    Uses the actual reward function for accurate scoring.
    """
    print("=" * 70)
    print("🎬 AUTO RECORD - SAVE ONLY COMPLETIONS")
    print("=" * 70)
    print(f"  Game:        {game_name}")
    print(f"  Model:       {model_path}")
    print(f"  Episodes:    {num_episodes}")
    print(f"  Max steps:   {max_steps}")
    print(f"  Output:      {output_dir}")
    print(f"  Epsilon:     {epsilon}")
    print("=" * 70)
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load agent and config
    agent, config = load_agent(model_path, game_name, device)
    
    # Load reward function
    reward_fn = get_game_reward(game_name, 'training')
    print(f"Reward function loaded")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create environment
    print(f"\nCreating environment: {game_name}")
    env = retro.make(
        game=game_name,
        state=retro.State.DEFAULT,
        scenario='scenario',
        render_mode='rgb_array'
    )
    
    env = FrameSkipWrapper(env, skip=frame_skip)
    env = FramePreprocessingWrapper(env, stack_size=4, resize_shape=(84, 84))
    env = ActionMappingWrapper(env, config['mapping'])
    env = SimpleRetroWrapper(
        env, max_steps=max_steps,
        detect_death=True,
        detect_level_complete=True,
        game_type=config['game_type'],
    )
    
    # Stats
    completions = 0
    deaths = 0
    timeouts = 0
    best_reward = -float('inf')
    best_steps = 0
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    action_names = config['action_names']
    
    print(f"\nStarting {num_episodes} episodes...\n")
    
    for episode in range(1, num_episodes + 1):
        obs, _ = env.reset()
        state = obs.astype(np.float32) / 255.0
        
        # Set up video writer
        temp_path = output_dir / f"_temp_ep{episode}.mp4"
        
        frame = env.render()
        if frame is None:
            frame = np.zeros((224, 320, 3), dtype=np.uint8)
        
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(temp_path), fourcc, fps, (w, h))
        
        # Tracking
        total_reward = 0.0
        total_env_reward = 0.0
        steps = 0
        done = False
        episode_result = "timeout"
        prev_info = {}
        steps_stuck = 0
        
        pbar = tqdm(total=max_steps, desc=f"Ep {episode:3d}/{num_episodes}", 
                   unit="step", leave=False)
        
        while not done and steps < max_steps:
            # Select action
            action_id = agent.act(state, game_name, eps=epsilon)
            
            # Render and write frame
            frame = env.render()
            if frame is not None:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                cv2.putText(frame_bgr, f"Ep: {episode} | Step: {steps}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame_bgr, f"Reward: {total_reward:.1f}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(frame_bgr, f"Action: {action_names.get(action_id, '?')}", (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                video_writer.write(frame_bgr)
            
            # Step environment
            next_obs, env_reward, terminated, truncated, info = env.step(action_id)
            next_state = next_obs.astype(np.float32) / 255.0
            done = terminated or truncated
            
            total_env_reward += env_reward
            
            # Calculate CUSTOM reward
            custom_reward = reward_fn(
                env_reward=env_reward,
                info=info if isinstance(info, dict) else {},
                prev_info=prev_info,
                steps_stuck=steps_stuck,
                stuck_threshold=20,
                action=action_id,
            )
            
            total_reward += custom_reward
            
            # Update stagnation tracking
            if isinstance(info, dict) and prev_info:
                info_rel = {k: v for k, v in info.items() 
                           if k in ['x', 'score', 'lives', 'coins', 'absolute_x']}
                prev_rel = {k: v for k, v in prev_info.items() 
                           if k in ['x', 'score', 'lives', 'coins', 'absolute_x']}
                if info_rel == prev_rel:
                    steps_stuck += 1
                else:
                    steps_stuck = 0
            
            if isinstance(info, dict):
                prev_info = info.copy()
            
            # Check result
            if isinstance(info, dict):
                if info.get('level_completed', False):
                    episode_result = "completed"
                elif info.get('death', False):
                    episode_result = "death"
            
            state = next_state
            steps += 1
            pbar.update(1)
            
            if done:
                pbar.set_postfix({
                    'result': episode_result, 
                    'reward': f'{total_reward:.0f}',
                    'env_r': f'{total_env_reward:.0f}'
                })
                break
        
        pbar.close()
        video_writer.release()
        
        # Process result
        if episode_result == "completed":
            # DOMINANT SPEEDRUN BONUS
            steps_remaining = max_steps - steps
            speedrun_bonus = 50000 + steps_remaining * 5000
            total_reward += speedrun_bonus
            completions += 1
            final_path = output_dir / f"{config['name'].replace(' ', '_')}_completed_ep{episode}_{timestamp}.mp4"
            import shutil
            shutil.move(str(temp_path), str(final_path))
            print(f"  ✅ Ep {episode:3d}: COMPLETED! Reward={total_reward:.0f} (env={total_env_reward:.0f}), Steps={steps} 💾 SAVED")
            
            if total_reward > best_reward:
                best_reward = total_reward
                best_steps = steps
                
        elif episode_result == "death":
            deaths += 1
            if temp_path.exists():
                temp_path.unlink()
            print(f"  💀 Ep {episode:3d}: DEATH at step {steps}, Reward={total_reward:.0f} (env={total_env_reward:.0f}) 🗑️ Discarded")
        else:
            timeouts += 1
            if temp_path.exists():
                temp_path.unlink()
            print(f"  ⏰ Ep {episode:3d}: TIMEOUT at step {steps}, Reward={total_reward:.0f} (env={total_env_reward:.0f}) 🗑️ Discarded")
    
    env.close()
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"📊 FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Episodes:      {num_episodes}")
    print(f"  Completions:   {completions} ({completions/num_episodes*100:.1f}%)")
    print(f"  Deaths:        {deaths} ({deaths/num_episodes*100:.1f}%)")
    print(f"  Timeouts:      {timeouts} ({timeouts/num_episodes*100:.1f}%)")
    print(f"  Best reward:   {best_reward:.0f} ({best_steps} steps)")
    print(f"\n  Videos saved:  {completions}")
    print(f"  Output dir:    {output_dir}")
    
    if completions > 0:
        print(f"\n  📹 Saved videos:")
        for f in sorted(output_dir.glob(f"*_completed_*_{timestamp}.mp4")):
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"     {f.name} ({size_mb:.1f} MB)")
    
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description='Auto-record best episodes')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--game', type=str, default='SonicTheHedgehog2-Genesis-v0', help='Game name')
    parser.add_argument('--output', type=str, default='results/videos/auto_best', help='Output directory')
    parser.add_argument('--episodes', type=int, default=50, help='Number of episodes')
    parser.add_argument('--max-steps', type=int, default=15000, help='Max steps per episode')
    parser.add_argument('--fps', type=int, default=30, help='Video FPS')
    parser.add_argument('--frame-skip', type=int, default=4, help='Frame skip')
    parser.add_argument('--epsilon', type=float, default=0.1, help='Exploration rate')
    
    args = parser.parse_args()
    
    record_episodes(
        model_path=args.model,
        game_name=args.game,
        output_dir=args.output,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        fps=args.fps,
        frame_skip=args.frame_skip,
        epsilon=args.epsilon,
    )


if __name__ == '__main__':
    main()