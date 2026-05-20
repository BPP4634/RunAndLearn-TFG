#!/usr/bin/env python3
"""
Transfer Learning: Use trained agents from Sonic, Mario, and MegaMan
as a base to train Castlevania IV.

This script:
1. Loads the 3 trained models
2. Combines their weights (weighted average)
3. Adds a new head for Castlevania
4. Trains only the new head (or full fine-tuning)

Usage:
    python scripts/transfer_learning.py \
        --sonic results/models/final_models/SonicTheHedgehog2_Genesis_aggressive_XXXX_final.pt \
        --mario results/models/final_models/SuperMarioWorld_Snes_aggressive_XXXX_final.pt \
        --megaman results/models/final_models/MegaMan2_Nes_aggressive_XXXX_final.pt \
        --episodes 500 \
        --phase exploration
"""

import argparse
import sys
import os
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import OrderedDict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.core.dqn_agent import DQNAgent
from src.core.multi_game_trainer import MultiGameTrainer

project_root = Path(__file__).parent.parent.parent

def load_model_weights(model_path, device='cpu'):
    """
    Load weights from a trained model.
    
    Returns:
        Dict with the state_dicts of the networks
    """
    print(f"   Loading: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if 'agent_state_dict' in checkpoint:
        return checkpoint['agent_state_dict']
    elif 'qnetwork_local' in checkpoint:
        return checkpoint
    else:
        raise ValueError(f"Unrecognized format in {model_path}")


def merge_models(sonic_weights, mario_weights, megaman_weights, 
                 sonic_weight=0.4, mario_weight=0.5, megaman_weight=0.1):
    """
    Combine weights from 3 models using weighted average.
    """
    print(f"\n🔀 Merging models:")
    print(f"   Sonic:   {sonic_weight*100:.0f}% (platformers + speed)")
    print(f"   Mario:   {mario_weight*100:.0f}% (platformers + items)")
    print(f"   MegaMan: {megaman_weight*100:.0f}% (boss fights + attack)")
    
    # Extract the actual state dicts (handle different checkpoint formats)
    if 'qnetwork_local' in sonic_weights:
        sonic_state = sonic_weights['qnetwork_local']
    else:
        sonic_state = sonic_weights
    
    if 'qnetwork_local' in mario_weights:
        mario_state = mario_weights['qnetwork_local']
    else:
        mario_state = mario_weights
    
    if 'qnetwork_local' in megaman_weights:
        megaman_state = megaman_weights['qnetwork_local']
    else:
        megaman_state = megaman_weights
    
    # Find common keys
    common_keys = set(sonic_state.keys()) & set(mario_state.keys()) & set(megaman_state.keys())
    
    # Filter base CNN keys (exclude game-specific heads)
    base_keys = [k for k in common_keys if 'action_heads' not in k]
    
    print(f"   Common keys (CNN base): {len(base_keys)}")
    for k in base_keys:
        print(f"      {k}: sonic={list(sonic_state[k].shape)}, mario={list(mario_state[k].shape)}, megaman={list(megaman_state[k].shape)}")
    
    merged = {}
    
    for key in base_keys:
        # Get tensors (they may be on different devices, so use .float() on each)
        s = sonic_state[key].float()
        m = mario_state[key].float()
        mm = megaman_state[key].float()
        
        # Weighted average
        merged[key] = (s * sonic_weight + m * mario_weight + mm * megaman_weight)
    
    # For action heads, use MegaMan's as base (boss fight → boss fight)
    for key in common_keys:
        if 'action_heads' in key:
            # Create equivalent key for Castlevania
            if 'MegaMan' in key:
                castlevania_key = key.replace('MegaMan2-Nes-v0', 'SuperCastlevaniaIV-Snes-v0')
                merged[castlevania_key] = megaman_state[key].float()
            elif 'Sonic' in key:
                castlevania_key = key.replace('SonicTheHedgehog2-Genesis-v0', 'SuperCastlevaniaIV-Snes-v0')
                merged[castlevania_key] = sonic_state[key].float()
            elif 'Mario' in key:
                castlevania_key = key.replace('SuperMarioWorld-Snes-v0', 'SuperCastlevaniaIV-Snes-v0')
                merged[castlevania_key] = mario_state[key].float()
    
    print(f"   Total keys in merged model: {len(merged)}")
    
    return merged

def create_temp_config(episodes: int, reward_phase: str = 'exploration',
                       game_name: str = 'SuperCastlevaniaIV-Snes-v0') -> str:
    """Creates temporary config for Castlevania."""
    config = {
        'training_games': [game_name],
        'num_episodes': episodes,
        'max_steps': 10000,
        'buffer_size': 100000,
        'batch_size': 32,
        'gamma': 0.99,
        'learning_rate': 0.0001,     # Lower LR for fine-tuning
        'tau': 1e-3,
        'update_every': 100,
        'eps_start': 0.5,             # Less initial exploration (already knows how to play)
        'eps_end': 0.02,
        'eps_decay': 150,
        'stuck_threshold': 20,
        'frame_skip': 4,
        'reward_phase': reward_phase,
        'speedrun_bonus_max': 300,
        'death_penalty_max': 30,
        'eval_freq': 50,
        'checkpoint_freq': 250,
        'log_freq': 10,
        'render': False,
    }
    
    config_path = f"/tmp/train_castlevania_transfer.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    return config_path


def main():
    parser = argparse.ArgumentParser(
        description="Transfer Learning for Castlevania IV"
    )
    parser.add_argument('--sonic', type=str, required=True,
                       help='Path to Sonic model')
    parser.add_argument('--mario', type=str, required=True,
                       help='Path to Mario model')
    parser.add_argument('--megaman', type=str, required=True,
                       help='Path to MegaMan model')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Training episodes')
    parser.add_argument('--phase', type=str, default='exploration',
                       choices=['exploration', 'training', 'aggressive'],
                       help='Reward phase')
    parser.add_argument('--game', type=str, default='SuperCastlevaniaIV-Snes-v0',
                       help='Castlevania game name')
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("=" * 70)
    print("🧠 TRANSFER LEARNING: Castlevania IV")
    print("=" * 70)
    print(f"  Sonic model:   {args.sonic}")
    print(f"  Mario model:   {args.mario}")
    print(f"  MegaMan model: {args.megaman}")
    print(f"  Target game:   {args.game}")
    print(f"  Episodes:      {args.episodes}")
    print(f"  Phase:         {args.phase}")
    print(f"  Timestamp:     {timestamp}")
    print("=" * 70)
    print()
    
    # ========================================================================
    # STEP 1: Load base models
    # ========================================================================
    print("📦 STEP 1: Loading base models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    sonic_weights = load_model_weights(args.sonic, device)
    mario_weights = load_model_weights(args.mario, device)
    megaman_weights = load_model_weights(args.megaman, device)
    
    print("   ✅ Models loaded")
    
    # ========================================================================
    # STEP 2: Combine models
    # ========================================================================
    print("\n🔀 STEP 2: Combining models...")
    
    merged_weights = merge_models(
        sonic_weights, mario_weights, megaman_weights,
        sonic_weight=0.4,      # Sonic: speed + platforms
        mario_weight=0.5,     # Mario: items + enemies
        megaman_weight=0.1    # MegaMan: boss fights
    )
    
    print("   ✅ Models combined")
    
    # ========================================================================
    # STEP 3: Create agent for Castlevania
    # ========================================================================
    print(f"\n🤖 STEP 3: Creating agent for {args.game}...")
    
    # Castlevania uses 13 universal actions
    n_actions = 13  # 0-12
    
    agent = DQNAgent(
        input_shape=(4, 84, 84),
        action_spaces={args.game: n_actions},
        device=device,
    )
    
    # Load combined weights (only those that match)
    current_state = agent.qnetwork_local.state_dict()
    
    loaded_count = 0
    skipped_count = 0
    
    for key, value in merged_weights.items():
        if key in current_state:
            if current_state[key].shape == value.shape:
                current_state[key] = value
                loaded_count += 1
            else:
                skipped_count += 1
    
    agent.qnetwork_local.load_state_dict(current_state)
    agent.qnetwork_target.load_state_dict(current_state)
    
    print(f"   Layers loaded: {loaded_count}")
    print(f"   Layers skipped (shape mismatch): {skipped_count}")
    print(f"   Total layers: {len(current_state)}")
    print("   ✅ Agent created with transferred weights")
    
    # ========================================================================
    # STEP 4: Save combined model
    # ========================================================================
    merged_path = f"results/models/final_models/CastlevaniaIV_Snes_transfer_base_{timestamp}.pt"
    os.makedirs("results/models/final_models", exist_ok=True)
    agent.save(merged_path)
    print(f"\n💾 Base model saved: {merged_path}")
    
    # ========================================================================
    # STEP 5: Train with the base model
    # ========================================================================
    print(f"\n🏋️ STEP 4: Training {args.game}...")
    
    config_path = create_temp_config(args.episodes, args.phase, args.game)
    
    # Create directories
    game_folder = args.game.replace('-v0', '').replace('-', '_')
    game_dir = Path('results/models/individual_games') / game_folder
    game_dir.mkdir(parents=True, exist_ok=True)
    
    # Create trainer
    trainer = MultiGameTrainer(config_path)
    
    # Override the agent with our pre-trained agent
    trainer.agent = agent
    
    # Train
    try:
        scores = trainer.train(args.episodes)
        
        # Save final model
        final_path = Path('results/models/final_models') / f"{game_folder}_transfer_{args.phase}_{timestamp}_final.pt"
        trainer.agent.save(str(final_path))
        
        history_path = game_dir / f"{game_folder}_transfer_{args.phase}_{timestamp}_history.pt"
        game_scores = scores.get(args.game, [])
        game_lengths = trainer.lengths.get(args.game, [])
        
        # After saving the final model and history.pt, add:

        # ====================================================================
        # SAVE LOG
        # ====================================================================
        game_completions = trainer.level_completions.get(args.game, [])
        game_deaths = trainer.deaths.get(args.game, [])
        game_max_x = trainer.max_positions.get(args.game, [])

        logs_dir = project_root / 'results' / 'logs'
        logs_dir.mkdir(parents=True, exist_ok=True)

        log_filename = f"{game_folder}_transfer_{args.phase}_{timestamp}.log"
        log_path = logs_dir / log_filename

        with open(log_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("TRAINING LOG (TRANSFER LEARNING)\n")
            f.write("=" * 70 + "\n")
            f.write(f"Game:        {args.game}\n")
            f.write(f"Phase:       {args.phase.upper()}\n")
            f.write(f"Timestamp:   {timestamp}\n")
            f.write(f"Episodes:    {len(game_scores)}\n")
            f.write(f"Transfer:    Sonic + Mario + MegaMan → Castlevania\n")
            f.write("\n")
            
            if game_scores:
                f.write("─" * 70 + "\n")
                f.write("SCORES\n")
                f.write("─" * 70 + "\n")
                for i, score in enumerate(game_scores):
                    f.write(f"  Episode {i+1:4d}: {score:12.2f}\n")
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
            f.write(f"Base models:\n")
            f.write(f"  Sonic:  {args.sonic}\n")
            f.write(f"  Mario:  {args.mario}\n")
            f.write(f"  MegaMan: {args.megaman}\n")
            f.write(f"Model: results/models/final_models/{game_folder}_transfer_{args.phase}_{timestamp}_final.pt\n")
            f.write(f"Log:   results/logs/{log_filename}\n")
            f.write("=" * 70 + "\n")

        print(f"📝 Log saved: results/logs/{log_filename}")
        
        torch.save({
            'scores': game_scores,
            'lengths': game_lengths,
            'epsilons': trainer.epsilons,
            'losses': trainer.losses,
            'config': trainer.config,
            'game': args.game,
            'phase': args.phase,
            'timestamp': timestamp,
            'transfer_learning': True,
            'base_models': {
                'sonic': args.sonic,
                'mario': args.mario,
                'megaman': args.megaman,
            },
        }, str(history_path))
        
        print(f"\n{'='*70}")
        print(f"✅ TRANSFER LEARNING COMPLETED")
        print(f"{'='*70}")
        print(f"  Base model:     {merged_path}")
        print(f"  Final model:    {final_path}")
        print(f"  History:        {history_path}")
        
        if game_scores:
            print(f"\n📊 Results:")
            print(f"  Episodes:        {len(game_scores)}")
            print(f"  Best score:      {max(game_scores):.2f}")
            print(f"  Final score:     {game_scores[-1]:.2f}")
            if len(game_scores) >= 20:
                print(f"  Avg (last 20):   {np.mean(game_scores[-20:]):.2f}")
        
        print(f"\n🎯 To continue training:")
        print(f"   python scripts/train_individual_game.py \\")
        print(f"       --game {args.game} \\")
        print(f"       --episodes 500 \\")
        print(f"       --phase training \\")
        print(f"       --load {final_path}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        trainer.close()
        if os.path.exists(config_path):
            os.remove(config_path)


if __name__ == '__main__':
    main()