# reinforcement_learning.py
#!/usr/bin/env python3
"""
Train a single game with the DQN agent.
Now loads configuration from platformer.yaml.

Usage:
    python src/training/reinforcement_learning.py --game SonicTheHedgehog2-Genesis-v0 --episodes 200 --phase exploration
    python src/training/reinforcement_learning.py --game SonicTheHedgehog2-Genesis-v0 --episodes 300 --phase training --load results/models/final_models/XXX_final.pt
    python src/training/reinforcement_learning.py --game SonicTheHedgehog2-Genesis-v0 --episodes 500 --phase aggressive
"""

import argparse
import os
import sys
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

from src.core.multi_game_trainer import MultiGameTrainer


def get_game_folder_name(game_name: str) -> str:
    """Convert game name to a clean folder format."""
    clean = game_name.replace('-v0', '')
    clean = clean.replace('-', '_')
    return clean


def find_main_yaml_config() -> str:
    """Find the main platformer.yaml configuration file."""
    possible_paths = [
        Path(__file__).parent.parent.parent / 'config' / 'categories' / 'platformer.yaml',
        Path(__file__).parent.parent.parent / 'config' / 'platformer.yaml',
        Path('config/categories/platformer.yaml'),
        Path('config/platformer.yaml'),
        Path('platformer.yaml'),
    ]
    
    for path in possible_paths:
        if path.exists():
            return str(path)
    
    return None


def create_game_specific_config(game_name: str, episodes: int, render: bool = False, 
                                reward_phase: str = 'training', 
                                yaml_path: str = None) -> str:
    """
    Create a temporary config for a single game by extracting from main YAML.
    """
    
    # Different epsilon values per phase
    if reward_phase == 'exploration':
        eps_start = 0.99
        eps_end = 0.10      # Keep exploring
        eps_decay = 150     # Slow decay
    elif reward_phase == 'training':
        eps_start = 0.7
        eps_end = 0.05      # Moderate
        eps_decay = 200
    else:  # aggressive
        eps_start = 0.3
        eps_end = 0.01      # Almost pure exploitation
        eps_decay = 300     # Slow decay to adapt
    
    if yaml_path is None:
        yaml_path = find_main_yaml_config()
    
    if yaml_path and os.path.exists(yaml_path):
        # Load main YAML
        with open(yaml_path, 'r') as f:
            main_config = yaml.safe_load(f)
        
        # Extract training parameters
        training_params = main_config.get('training', {})
        obs_params = main_config.get('observation_space', {})
        default_reward = main_config.get('default_reward_config', {})
        
        # Find the specific game config
        game_config = None
        for game in main_config.get('training_games', []):
            if isinstance(game, dict) and game.get('name') == game_name:
                game_config = game
                break
        
        # Build config for this game
        config = {
            'training_games': [game_name],
            'num_episodes': episodes,
            'max_steps': default_reward.get('max_steps', 10000),
            'buffer_size': training_params.get('buffer_size', 100000),
            'batch_size': training_params.get('batch_size', 32),
            'gamma': training_params.get('gamma', 0.99),
            'learning_rate': training_params.get('learning_rate', 0.0001),
            'tau': training_params.get('tau', 1e-3),
            'update_every': training_params.get('update_every', 100),
            'eps_start': eps_start,
            'eps_end': eps_end,
            'eps_decay': eps_decay,
            'stuck_threshold': default_reward.get('stuck_threshold', 20),
            'frame_skip': obs_params.get('frame_skip', 4),
            'reward_phase': reward_phase,
            'level_complete_score_threshold': 1000,
            'speedrun_bonus_max': 300,
            'death_penalty_max': 30,
            'eval_freq': training_params.get('eval_freq', 100),
            'checkpoint_freq': training_params.get('checkpoint_freq', 500),
            'log_freq': training_params.get('log_freq', 10),
            'render': render,
        }
        
        # Add game-specific reward config if present
        if game_config and 'reward_config' in game_config:
            config['game_specific_reward'] = game_config['reward_config']
        
    else:
        # Fallback to default config
        config = {
            'training_games': [game_name],
            'num_episodes': episodes,
            'max_steps': 10000,
            'buffer_size': 100000,
            'batch_size': 32,
            'gamma': 0.99,
            'learning_rate': 0.0001,
            'tau': 1e-3,
            'update_every': 100,
            'eps_start': eps_start,
            'eps_end': eps_end,
            'eps_decay': eps_decay,
            'stuck_threshold': 20,
            'frame_skip': 4,
            'reward_phase': reward_phase,
            'level_complete_score_threshold': 1000,
            'speedrun_bonus_max': 300,
            'death_penalty_max': 30,
            'eval_freq': 100,
            'checkpoint_freq': 500,
            'log_freq': 10,
            'render': render,
        }
    
    config_path = f"/tmp/train_{game_name.replace('-', '_')}_{reward_phase}.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    return config_path


def main():
    parser = argparse.ArgumentParser(description="Train a single platformer game with DQN")
    parser.add_argument('--game', type=str, default='SonicTheHedgehog2-Genesis-v0', help='Game to train')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes to train')
    parser.add_argument('--render', action='store_true', help='Render the game during training')
    parser.add_argument('--config', type=str, default=None, help='Path to YAML config file (optional)')
    parser.add_argument('--load', type=str, default=None, help='Path to checkpoint to resume training')
    parser.add_argument('--phase', type=str, default='training',
                       choices=['exploration', 'training', 'aggressive'],
                       help='Reward phase')
    parser.add_argument('--use-main-yaml', action='store_true', default=True,
                       help='Use main platformer.yaml for configuration')
    
    args = parser.parse_args()
    
    # ========================================================================
    # FOLDER CONFIGURATION
    # ========================================================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    game_folder = get_game_folder_name(args.game)
    phase_str = args.phase
    
    project_root = Path(__file__).parent.parent.parent
    models_base = project_root / 'results' / 'models'
    checkpoints_dir = models_base / 'checkpoints'
    final_models_dir = models_base / 'final_models'
    game_dir = models_base / 'individual_games' / game_folder
    logs_dir = project_root / 'results' / 'logs'
    
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    final_models_dir.mkdir(parents=True, exist_ok=True)
    game_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    log_filename = f"{game_folder}_{phase_str}_{timestamp}.log"
    log_path = logs_dir / log_filename
    
    # ========================================================================
    # DISPLAY INITIAL INFORMATION
    # ========================================================================
    print("=" * 70)
    print(f"🎮 INDIVIDUAL GAME TRAINER")
    print("=" * 70)
    print(f"  Game:        {args.game}")
    print(f"  Phase:       {phase_str.upper()}")
    print(f"  Episodes:    {args.episodes}")
    print(f"  Timestamp:   {timestamp}")
    print(f"  Log:         results/logs/{log_filename}")
    print("=" * 70)
    print()
    
    # ========================================================================
    # CREATE CONFIGURATION
    # ========================================================================
    if args.config:
        config_path = args.config
        print(f"✅ Using user-provided config: {config_path}")
    elif args.use_main_yaml:
        yaml_path = find_main_yaml_config()
        if yaml_path:
            print(f"✅ Using main YAML config: {yaml_path}")
            config_path = create_game_specific_config(
                args.game, args.episodes, args.render, args.phase, yaml_path
            )
            print(f"✅ Created game-specific config: {config_path}")
        else:
            print(f"⚠️ Main YAML config not found, using default config")
            config_path = create_game_specific_config(
                args.game, args.episodes, args.render, args.phase, None
            )
    else:
        config_path = create_game_specific_config(
            args.game, args.episodes, args.render, args.phase, None
        )
        print(f"✅ Created default config: {config_path}")
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    trainer = None
    final_model_path = None
    game_scores = []
    game_lengths = []
    game_completions = []
    game_deaths = []
    game_max_x = []
    
    try:
        print(f"\n🕹️  Creating trainer...")
        trainer = MultiGameTrainer(config_path)
        
        if args.load:
            print(f"📂 Loading checkpoint: {args.load}")
            trainer.load_checkpoint(args.load)
        
        print()
        scores = trainer.train(args.episodes)
        
        # Collect data
        game_scores = scores.get(args.game, [])
        game_lengths = trainer.lengths.get(args.game, [])
        game_completions = trainer.level_completions.get(args.game, [])
        game_deaths = trainer.deaths.get(args.game, [])
        game_max_x = trainer.max_positions.get(args.game, [])
        
        # Save model
        model_filename = f"{game_folder}_{phase_str}_{timestamp}"
        history_filename = f"{game_folder}_{phase_str}_{timestamp}_history"
        
        final_model_path = final_models_dir / f"{model_filename}_final.pt"
        trainer.agent.save(str(final_model_path))
        
        game_model_path = game_dir / f"{model_filename}_final.pt"
        game_history_path = game_dir / f"{history_filename}.pt"
        
        import shutil
        shutil.copy2(str(final_model_path), str(game_model_path))
        
        torch.save({
            'scores': game_scores,
            'lengths': game_lengths,
            'completions': game_completions,
            'deaths': game_deaths,
            'max_positions': game_max_x,
            'epsilons': trainer.epsilons,
            'losses': trainer.losses,
            'config': trainer.config,
            'game': args.game,
            'phase': args.phase,
            'timestamp': timestamp,
        }, str(game_history_path))
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted by user")
        if trainer is not None:
            interrupt_path = game_dir / f"{game_folder}_{phase_str}_{timestamp}_interrupted.pt"
            trainer.agent.save(str(interrupt_path))
            game_scores = trainer.scores.get(args.game, [])
            game_lengths = trainer.lengths.get(args.game, [])
            torch.save({
                'scores': game_scores,
                'lengths': game_lengths,
                'epsilons': trainer.epsilons,
                'losses': trainer.losses,
                'config': trainer.config,
                'game': args.game,
                'phase': args.phase,
                'timestamp': timestamp,
                'interrupted': True,
            }, str(game_dir / f"{game_folder}_{phase_str}_{timestamp}_history_interrupted.pt"))
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    finally:
        if trainer is not None:
            trainer.close()
        if 'config_path' in locals() and os.path.exists(config_path) and config_path.startswith('/tmp/'):
            os.remove(config_path)
    
    # ========================================================================
    # SAVE LOG
    # ========================================================================
    with open(log_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("TRAINING LOG\n")
        f.write("=" * 70 + "\n")
        f.write(f"Game:        {args.game}\n")
        f.write(f"Phase:       {phase_str.upper()}\n")
        f.write(f"Timestamp:   {timestamp}\n")
        f.write(f"Episodes:    {len(game_scores)}\n")
        f.write("\n")
        
        if game_scores:
            f.write("─" * 70 + "\n")
            f.write("SCORES\n")
            f.write("─" * 70 + "\n")
            for i, score in enumerate(game_scores):
                f.write(f"  Episode {i+1:4d}: {score:10.2f}\n")
            f.write("\n")
            f.write(f"  Episodes:      {len(game_scores)}\n")
            f.write(f"  Best score:    {max(game_scores):.2f}\n")
            f.write(f"  Final score:   {game_scores[-1]:.2f}\n")
            f.write(f"  Avg score:     {np.mean(game_scores):.2f}\n")
            if len(game_scores) >= 20:
                f.write(f"  Avg (last 20): {np.mean(game_scores[-20:]):.2f}\n")
            f.write("\n")
        
        if game_lengths:
            f.write("─" * 70 + "\n")
            f.write("STEPS\n")
            f.write("─" * 70 + "\n")
            f.write(f"  Avg length:    {np.mean(game_lengths):.0f}\n")
            f.write(f"  Max length:    {max(game_lengths)}\n")
            f.write(f"  Min length:    {min(game_lengths)}\n")
            f.write("\n")
        
        if game_completions:
            total_comp = sum(game_completions)
            f.write("─" * 70 + "\n")
            f.write("LEVEL COMPLETIONS\n")
            f.write("─" * 70 + "\n")
            f.write(f"  Completed:     {total_comp}/{len(game_completions)}\n")
            f.write(f"  Rate:          {(total_comp/len(game_completions))*100:.1f}%\n")
            f.write("\n")
        
        if game_deaths:
            total_deaths = sum(game_deaths)
            f.write("─" * 70 + "\n")
            f.write("DEATHS\n")
            f.write("─" * 70 + "\n")
            f.write(f"  Deaths:        {total_deaths}/{len(game_deaths)}\n")
            f.write(f"  Rate:          {(total_deaths/len(game_deaths))*100:.1f}%\n")
            f.write("\n")
        
        if game_max_x:
            f.write("─" * 70 + "\n")
            f.write("MAX POSITION\n")
            f.write("─" * 70 + "\n")
            f.write(f"  Best max X:    {max(game_max_x):.0f}\n")
            f.write(f"  Avg max X:     {np.mean(game_max_x):.0f}\n")
            f.write("\n")
        
        if trainer is not None and trainer.epsilons:
            f.write("─" * 70 + "\n")
            f.write("EPSILONS\n")
            f.write("─" * 70 + "\n")
            f.write(f"  Start:         {trainer.epsilons[0]:.4f}\n")
            f.write(f"  End:           {trainer.epsilons[-1]:.4f}\n")
            f.write("\n")
        
        f.write("=" * 70 + "\n")
        if final_model_path and final_model_path.exists():
            f.write(f"Model: results/models/final_models/{model_filename}_final.pt\n")
        f.write(f"Log:   results/logs/{log_filename}\n")
        f.write("=" * 70 + "\n")
    
    # ========================================================================
    # DISPLAY LOG
    # ========================================================================
    print(f"\n📝 Log saved. Content:\n")
    with open(log_path, 'r') as f:
        print(f.read())
    
    if final_model_path and final_model_path.exists():
        print(f"🎯 Model ready to use:")
        print(f"   python src/reports/record_gameplay.py --model {final_model_path} --game {args.game}")


if __name__ == "__main__":
    main()