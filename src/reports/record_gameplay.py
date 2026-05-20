# record_gameplay.py (modified version)
#!/usr/bin/env python3
"""
Record gameplay video of a trained DQN agent with real-time visualization.
At the end, you can choose to save or discard the video.

Now loads configuration from platformer.yaml.

Usage:
    python scripts/reports/record_gameplay.py \
        --model <path to model> \
        --game <game name> \
        --output <video path> \
        --episodes 1 \
        --max-steps 12000 \
        --fps 30 \
        --frame-skip 4 \
        --epsilon 0.01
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

try:
    import stable_retro as retro
    print("✅ Using stable_retro")
except ImportError:
    import retro
    print("⚠️ Using retro")

from src.core.dqn_agent import DQNAgent
from src.core.game_wrappers import (
    ActionMappingWrapper,
    FramePreprocessingWrapper,
    FrameSkipWrapper,
    SimpleRetroWrapper,
)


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
            
            # Convert string/int arrays to int lists
            converted_mapping = {}
            for action_id, button_combo in action_mapping.items():
                action_id = int(action_id)
                if isinstance(button_combo, list):
                    converted_mapping[action_id] = [int(b) for b in button_combo]
                else:
                    converted_mapping[action_id] = [int(button_combo)]
            
            mappings[game_name] = converted_mapping
    
    return mappings


# Load mappings from YAML
YAML_MAPPINGS = load_action_mappings_from_yaml()

# Fallback to hardcoded mappings (only if YAML is not available)
if not YAML_MAPPINGS:
    print("⚠️ Using hardcoded fallback mappings")
    
    SONIC_ACTION_MAPPING = {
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

    MARIO_ACTION_MAPPING = {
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

    MEGAMAN_ACTION_MAPPING = {
        0:  [0, 0, 0, 0, 0, 0, 0, 0, 0],   # NOOP
        1:  [0, 0, 0, 0, 0, 0, 1, 0, 0],    # LEFT
        2:  [0, 0, 0, 0, 0, 0, 0, 1, 0],    # RIGHT
        3:  [0, 1, 0, 0, 0, 0, 0, 0, 0],    # JUMP (A)
        4:  [0, 1, 0, 0, 0, 0, 1, 0, 0],    # LEFT_JUMP (LEFT + A)
        5:  [0, 1, 0, 0, 0, 0, 0, 1, 0],    # RIGHT_JUMP (RIGHT + A)
        6:  [0, 0, 0, 0, 0, 1, 0, 0, 0],    # DOWN
        7:  [0, 0, 0, 0, 1, 0, 0, 0, 0],    # UP
        8:  [1, 0, 0, 0, 0, 0, 0, 0, 0],    # ATTACK = SHOOT (B)
        9:  [1, 0, 0, 0, 0, 0, 1, 0, 0],    # LEFT_ATTACK
        10: [1, 0, 0, 0, 0, 0, 0, 1, 0],    # RIGHT_ATTACK
        11: [1, 1, 0, 0, 0, 0, 1, 0, 0],    # LEFT_JUMP_ATTACK
        12: [1, 1, 0, 0, 0, 0, 0, 1, 0],    # RIGHT_JUMP_ATTACK
    }

    CASTLEVANIA_ACTION_MAPPING = {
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
        'SonicTheHedgehog2-Genesis-v0': SONIC_ACTION_MAPPING,
        'SuperMarioWorld-Snes-v0': MARIO_ACTION_MAPPING,
        'MegaMan2-Nes-v0': MEGAMAN_ACTION_MAPPING,
        'SuperCastlevaniaIV-Snes-v0': CASTLEVANIA_ACTION_MAPPING,
    }


ACTION_NAMES = {
    'Sonic': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
              6: "DOWN", 7: "UP", 8: "C_SPN", 9: "C_L_SPN", 10: "C_R_SPN", 11: "L_JPA", 12: "R_JPA"},
    'Mario': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "TWIRL", 4: "L_TWL", 5: "R_TWL",
              6: "DOWN", 7: "UP", 8: "RUN", 9: "L_RUN", 10: "R_RUN", 11: "L_TW_R", 12: "R_TW_R"},
    'MegaMan': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                6: "DOWN", 7: "UP", 8: "ATK", 9: "L_ATK", 10: "R_ATK", 11: "L_JA", 12: "R_JA"},
    'Castlevania': {0: "NOOP", 1: "LEFT", 2: "RIGHT", 3: "JUMP", 4: "L_JMP", 5: "R_JMP",
                    6: "DOWN", 7: "UP", 8: "WHIP", 9: "L_WHP", 10: "R_WHP", 11: "L_JW", 12: "R_JW"},
}


def get_game_config(game_name):
    """Gets game-specific configuration from YAML mappings."""
    if 'Sonic' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SonicTheHedgehog2-Genesis-v0')),
            'action_names': ACTION_NAMES['Sonic'],
            'game_type': 'sonic',
            'info_keys': ['x', 'rings', 'score', 'lives'],
        }
    elif 'Mario' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SuperMarioWorld-Snes-v0')),
            'action_names': ACTION_NAMES['Mario'],
            'game_type': 'mario',
            'info_keys': ['x', 'coins', 'score', 'lives', 'absolute_x'],
        }
    elif 'MegaMan' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('MegaMan2-Nes-v0')),
            'action_names': ACTION_NAMES['MegaMan'],
            'game_type': 'megaman',
            'info_keys': ['x', 'y', 'health', 'boss_health', 'lives', 'score'],
        }
    elif 'Castlevania' in game_name:
        return {
            'mapping': YAML_MAPPINGS.get(game_name, YAML_MAPPINGS.get('SuperCastlevaniaIV-Snes-v0')),
            'action_names': ACTION_NAMES['Castlevania'],
            'game_type': 'castlevania',
            'info_keys': ['x', 'y', 'health', 'boss_health', 'lives', 'score'],
        }
    else:
        # Generic fallback
        return {
            'mapping': YAML_MAPPINGS.get('SonicTheHedgehog2-Genesis-v0'),
            'action_names': ACTION_NAMES['Sonic'],
            'game_type': 'sonic',
            'info_keys': ['x', 'score', 'lives'],
        }


def load_dqn_model(model_path, game_name, device):
    """Load a saved DQN model."""
    print(f"📦 Loading model from: {model_path}")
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
    print(f"✅ Model loaded ({n_actions} actions)")
    
    return agent, config


def create_overlay(frame, info, action_name, step, total_reward, 
                   game_config, death_detected, level_completed):
    """Creates informative overlay on the frame."""
    h, w = frame.shape[:2]
    overlay_height = 100
    overlay = np.zeros((overlay_height, w, 3), dtype=np.uint8)
    overlay.fill(30)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Line 1: Step, Action, Status
    y = 20
    cv2.putText(overlay, f"Step: {step}  |  Action: {action_name}", (8, y),
               font, 0.5, (255, 255, 255), 1)
    
    if death_detected:
        status = "💀 DEATH"
        color = (0, 0, 255)
    elif level_completed:
        status = "🏁 COMPLETED"
        color = (0, 255, 0)
    else:
        status = "▶️ PLAYING"
        color = (200, 200, 200)
    
    cv2.putText(overlay, status, (w - 200, y), font, 0.5, color, 1)
    
    # Line 2: Reward + Info
    y = 45
    cv2.putText(overlay, f"Reward: {total_reward:.1f}", (8, y),
               font, 0.5, (255, 255, 0), 1)
    
    x_offset = 200
    if isinstance(info, dict):
        for key in game_config['info_keys']:
            if key in info:
                val = info[key]
                if isinstance(val, float):
                    text = f"{key}: {val:.0f}"
                else:
                    text = f"{key}: {val}"
                cv2.putText(overlay, text, (x_offset, y), font, 0.45, (200, 200, 200), 1)
                x_offset += 130
    
    # Line 3: Controls
    y = 70
    cv2.putText(overlay, "ESC: Stop & Ask | S: Save now | D: Discard", (8, y),
               font, 0.4, (150, 150, 150), 1)
    
    return np.vstack([frame, overlay])


def record_gameplay(
    model_path, game_name, output_path,
    num_episodes=1, max_steps=12000, fps=30,
    frame_skip=4, epsilon=0.01,
):
    """Records video of trained agent with real-time visualization."""
    print("=" * 70)
    print(f"🎬 RECORDING GAMEPLAY")
    print("=" * 70)
    print(f"  Game: {game_name}")
    print(f"  Model: {model_path}")
    print(f"  Episodes: {num_episodes} | Max steps: {max_steps}")
    print(f"  FPS: {fps} | Frame skip: {frame_skip} | Epsilon: {epsilon}")
    print("=" * 70)
    print()
    print("🎮 CONTROLS DURING RECORDING:")
    print("   ESC  = Stop and ask to save")
    print("   S    = Save video now")
    print("   D    = Discard video")
    print("   Q    = Exit without saving")
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    
    # Load model and config
    agent, game_config = load_dqn_model(model_path, game_name, device)
    
    # Create environment
    print(f"\n🎮 Creating environment: {game_name}")
    env = retro.make(
        game=game_name,
        state=retro.State.DEFAULT,
        scenario='scenario',
        render_mode='rgb_array'
    )
    
    env = FrameSkipWrapper(env, skip=frame_skip)
    env = FramePreprocessingWrapper(env, stack_size=4, resize_shape=(84, 84))
    env = ActionMappingWrapper(env, game_config['mapping'])
    env = SimpleRetroWrapper(
        env, max_steps=max_steps,
        detect_death=True, detect_level_complete=True,
        game_type=game_config['game_type'],
    )
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    # Create window
    window_name = f"Recording: {game_name} (ESC=Stop, S=Save, D=Discard)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    
    videos_saved = []
    episodes_completed = 0
    
    for episode in range(num_episodes):
        print(f"\n{'='*70}")
        print(f"📹 Episode {episode + 1}/{num_episodes}")
        print(f"{'='*70}")
        
        # Temporary path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_path = f"/tmp/gameplay_temp_{timestamp}_ep{episode+1}.mp4"
        
        if num_episodes > 1:
            base, ext = os.path.splitext(output_path)
            final_path = f"{base}_ep{episode + 1}{ext}"
        else:
            final_path = output_path
        
        # Reset
        obs, _ = env.reset()
        frame = env.render() if hasattr(env, 'render') else np.zeros((224, 320, 3), dtype=np.uint8)
        
        h, w = frame.shape[:2]
        overlay_h = 100
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(temp_path, fourcc, fps, (w, h + overlay_h))
        
        # Variables
        total_reward = 0
        steps = 0
        action_counts = {}
        death_detected = False
        level_completed = False
        episode_ended_by = "timeout"
        save_video = None  # None = ask at end, True = save, False = discard
        stop_recording = False
        last_frame_with_overlay = None
        
        while steps < max_steps and not stop_recording:
            # Preprocess state
            state = obs.astype(np.float32) / 255.0
            
            # Select action
            action_id = agent.act(state, game_name, eps=epsilon)
            action_counts[action_id] = action_counts.get(action_id, 0) + 1
            action_name = game_config['action_names'].get(action_id, str(action_id))
            
            # Render frame
            frame = env.render() if hasattr(env, 'render') else np.zeros((h, w, 3), dtype=np.uint8)
            
            # Create overlay
            frame_with_overlay = create_overlay(
                frame, {} if not hasattr(env, 'prev_info') or not isinstance(env.prev_info, dict) else env.prev_info,
                action_name, steps, total_reward, game_config,
                death_detected, level_completed
            )
            last_frame_with_overlay = frame_with_overlay.copy()
            
            # Write frame
            video_writer.write(cv2.cvtColor(frame_with_overlay, cv2.COLOR_RGB2BGR))
            
            # Show in window
            display_frame = cv2.resize(frame_with_overlay, (640, 480))
            display_frame_bgr = cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow(window_name, display_frame_bgr)
            
            # Handle keys (shorter waitKey for better response)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                stop_recording = True
                episode_ended_by = "user_stopped"
                print(f"\n   ⏸️  Recording stopped by user")
            elif key == ord('s'):
                save_video = True
                stop_recording = True
                episode_ended_by = "user_saved"
                print(f"\n   💾 Saving video...")
            elif key == ord('d'):
                save_video = False
                stop_recording = True
                episode_ended_by = "user_discarded"
                print(f"\n   🗑️  Discarding video...")
            elif key == ord('q'):
                save_video = False
                stop_recording = True
                episode_ended_by = "user_quit"
                print(f"\n   🚪 Exiting...")
            
            # Step in environment
            next_obs, reward, terminated, truncated, info = env.step(action_id)
            done = terminated or truncated
            
            total_reward += reward
            steps += 1
            
            # Detect death or level completion
            if isinstance(info, dict):
                if info.get('death', False):
                    death_detected = True
                    episode_ended_by = "death"
                if info.get('level_completed', False):
                    level_completed = True
                    episode_ended_by = "completed"
            
            obs = next_obs
            
            if done and not stop_recording:
                # Record final frames with result
                for _ in range(fps):  # 1 second
                    frame = env.render() if hasattr(env, 'render') else np.zeros((h, w, 3), dtype=np.uint8)
                    info_dict = info if isinstance(info, dict) else {}
                    frame_with_overlay = create_overlay(
                        frame, info_dict, action_name, steps, total_reward,
                        game_config, death_detected, level_completed
                    )
                    video_writer.write(cv2.cvtColor(frame_with_overlay, cv2.COLOR_RGB2BGR))
                    
                    display_frame = cv2.resize(frame_with_overlay, (640, 480))
                    cv2.imshow(window_name, display_frame)
                    if cv2.waitKey(33) & 0xFF in [27, ord('s'), ord('d'), ord('q')]:
                        break
                
                break
        
        video_writer.release()
        
        # Console summary
        print(f"\n   {'='*50}")
        print(f"   📊 Episode {episode + 1} Summary:")
        print(f"   {'='*50}")
        print(f"   End reason: {episode_ended_by.upper()}")
        print(f"   Steps: {steps} | Reward: {total_reward:.1f}")
        
        info_dict = info if isinstance(info, dict) else {}
        for key in game_config['info_keys']:
            if key in info_dict:
                print(f"   {key}: {info_dict[key]}")
        
        total_actions = sum(action_counts.values())
        if total_actions > 0:
            print(f"   Actions:")
            for aid, count in sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                pct = count / total_actions * 100
                print(f"     {game_config['action_names'].get(aid, str(aid)):8s}: {count:5d} ({pct:5.1f}%)")
        
        # Decide whether to save or discard
        if save_video is None:
            # Ask the user
            print(f"\n   {'='*50}")
            print(f"   What do you want to do with the video?")
            print(f"   [S] Save  [D] Discard  [V] View before deciding")
            print(f"   {'='*50}")
            
            # Show last frame
            if last_frame_with_overlay is not None:
                display_frame = cv2.resize(last_frame_with_overlay, (640, 480))
                cv2.imshow(window_name, display_frame)
            
            while save_video is None:
                key = cv2.waitKey(0) & 0xFF
                if key == ord('s'):
                    save_video = True
                    print("   ✅ SAVING video...")
                elif key == ord('d'):
                    save_video = False
                    print("   🗑️  DISCARDING video...")
                elif key == ord('v'):
                    # Play the temporary video
                    print("   ▶️  Playing temporary video...")
                    cap = cv2.VideoCapture(temp_path)
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        display = cv2.resize(frame, (640, 480))
                        cv2.imshow(window_name, display)
                        if cv2.waitKey(33) & 0xFF in [27, ord('s'), ord('d')]:
                            break
                    cap.release()
                    print("   Playback finished.")
                    print("   [S] Save  [D] Discard")
        
        if save_video:
            # Move from temp to final destination
            import shutil
            shutil.copy2(temp_path, final_path)
            videos_saved.append(final_path)
            size_mb = os.path.getsize(final_path) / (1024 * 1024)
            print(f"   💾 Video saved: {final_path} ({size_mb:.1f} MB)")
        else:
            print(f"   🗑️  Video discarded")
        
        # Clean up temp
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        episodes_completed += 1
    
    cv2.destroyAllWindows()
    env.close()
    
    print(f"\n{'='*70}")
    print(f"🎬 RECORDING COMPLETE!")
    print(f"{'='*70}")
    print(f"  Episodes recorded: {episodes_completed}/{num_episodes}")
    print(f"  Videos saved: {len(videos_saved)}")
    
    if videos_saved:
        print(f"\n  Saved videos:")
        for v in videos_saved:
            size_mb = os.path.getsize(v) / (1024 * 1024)
            print(f"    {v} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description='Record gameplay with live preview')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--game', type=str, default='SonicTheHedgehog2-Genesis-v0', help='Game name')
    parser.add_argument('--output', type=str, default='results/videos/gameplay.mp4', help='Output path')
    parser.add_argument('--episodes', type=int, default=1, help='Number of episodes')
    parser.add_argument('--max-steps', type=int, default=12000, help='Max steps')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    parser.add_argument('--frame-skip', type=int, default=4, help='Frame skip')
    parser.add_argument('--epsilon', type=float, default=0.01, help='Exploration')
    
    args = parser.parse_args()
    
    record_gameplay(
        model_path=args.model,
        game_name=args.game,
        output_path=args.output,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        fps=args.fps,
        frame_skip=args.frame_skip,
        epsilon=args.epsilon,
    )


if __name__ == '__main__':
    main()