#!/usr/bin/env python3
"""
Train a game in 3 phases automatically:
1. EXPLORATION (200 episodes)
2. TRAINING (300 episodes)  
3. AGGRESSIVE (500 episodes)

Each phase loads the final model from the previous phase.

Usage:
    python src/training/curriculum_learning.py --game SonicTheHedgehog2-Genesis-v0
    python src/training/curriculum_learning.py --game SuperMarioWorld-Snes-v0 --episodes 200,300,500
"""

import argparse
import os
import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime, timedelta


def get_game_folder_name(game_name: str) -> str:
    """Convert game name to a clean folder format."""
    clean = game_name.replace('-v0', '')
    clean = clean.replace('-', '_')
    return clean

def run_phase(game_name: str, episodes: int, phase: str, 
              previous_model: str = None) -> str:
    """Execute a training phase."""
    print(f"\n{'='*70}")
    print(f"🚀 STARTING PHASE: {phase.upper()}")
    print(f"{'='*70}")
    print(f"  Game: {game_name}")
    print(f"  Episodes: {episodes}")
    print(f"  Previous model: {previous_model if previous_model else 'None (from scratch)'}")
    print(f"{'='*70}\n")
    
    project_root = Path(__file__).parent.parent.parent  # RunAndLearn/
    
    cmd = [
        sys.executable,
        '-m', 'src.training.reinforcement_learning',
        '--game', game_name,
        '--episodes', str(episodes),
        '--phase', phase.lower(),
    ]
    
    if previous_model:
        cmd.extend(['--load', previous_model])
    
    print(f"🖥️  Executing: {' '.join(cmd)}")
    print(f"📁 Working directory: {project_root}")
    print()
    
    start_time = time.time()
    result = subprocess.run(
        cmd, 
        capture_output=False, 
        text=True,
        cwd=str(project_root)
    )
    elapsed = time.time() - start_time
    
    if result.returncode != 0:
        print(f"\n❌ Phase {phase.upper()} FAILED (code {result.returncode})")
        return None
    
    print(f"\n✅ Phase {phase.upper()} COMPLETED in {elapsed/60:.1f} minutes")
    
    # Search for the final model generated
    game_folder = get_game_folder_name(game_name)
    final_models_dir = project_root / 'results' / 'models' / 'final_models'
    
    if not final_models_dir.exists():
        print(f"   ⚠️ Directory not found {final_models_dir}")
        return None
    
    pattern = f"{game_folder}_{phase}_*_final.pt"
    matching_files = sorted(final_models_dir.glob(pattern), key=os.path.getmtime, reverse=True)
    
    if matching_files:
        model_path = str(matching_files[0])
        print(f"   📦 Generated model: {model_path}")
        return model_path
    else:
        print(f"   ⚠️ Final model not found for {phase}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Train a game in 3 phases automatically")
    parser.add_argument('--game', type=str, required=True, help='Game to train')
    parser.add_argument('--episodes', type=str, default='200,300,500', help='Episodes per phase')
    
    args = parser.parse_args()
    
    try:
        ep_parts = args.episodes.split(',')
        episodes_exploration = int(ep_parts[0])
        episodes_training = int(ep_parts[1]) if len(ep_parts) > 1 else 300
        episodes_aggressive = int(ep_parts[2]) if len(ep_parts) > 2 else 500
    except (ValueError, IndexError):
        print("❌ Invalid --episodes format. Use: 200,300,500")
        return
    
    game_name = args.game
    game_folder = get_game_folder_name(game_name)
    project_root = Path(__file__).parent.parent.parent
    
    total_episodes = episodes_exploration + episodes_training + episodes_aggressive
    now = datetime.now()
    
    print("=" * 70)
    print("🎮 COMPLETE TRAINING (3 PHASES)")
    print("=" * 70)
    print(f"  Game:      {game_name}")
    print(f"  Folder:    results/models/individual_games/{game_folder}/")
    print()
    print(f"  📅 Training plan:")
    print(f"  ┌─────────────────────────────────────────────────────┐")
    print(f"  │ Phase 1: EXPLORATION  │ {episodes_exploration:4d} episodes │ ~{episodes_exploration * 2 // 60} min    │")
    print(f"  │ Phase 2: TRAINING     │ {episodes_training:4d} episodes │ ~{episodes_training * 2 // 60} min    │")
    print(f"  │ Phase 3: AGGRESSIVE   │ {episodes_aggressive:4d} episodes │ ~{episodes_aggressive * 2 // 60} min    │")
    print(f"  │─────────────────────────────────────────────────────│")
    print(f"  │ TOTAL                │ {total_episodes:4d} episodes │ ~{total_episodes * 2 // 60} min    │")
    print(f"  └─────────────────────────────────────────────────────┘")
    print()
    
    estimated_minutes = total_episodes * 2 / 60
    estimated_completion = now + timedelta(minutes=estimated_minutes)
    print(f"  ⏱️  Start:       {now.strftime('%H:%M:%S')}")
    print(f"  ⏱️  Estimated:   {estimated_completion.strftime('%H:%M:%S')}")
    print(f"  ⏱️  Duration:    ~{estimated_minutes:.0f} minutes")
    print("=" * 70)
    
    # Run phases
    models = {}
    
    print(f"\n{'#'*70}")
    print(f"# PHASE 1/3: EXPLORATION")
    print(f"{'#'*70}")
    model_exp = run_phase(game_name, episodes_exploration, 'exploration')
    models['exploration'] = model_exp
    if not model_exp:
        print("\n❌ Training interrupted: EXPLORATION phase failed")
        return
    
    print(f"\n⏸️  Pausing for 5 seconds...")
    time.sleep(5)
    
    print(f"\n{'#'*70}")
    print(f"# PHASE 2/3: TRAINING")
    print(f"{'#'*70}")
    model_train = run_phase(game_name, episodes_training, 'training', model_exp)
    models['training'] = model_train
    if not model_train:
        model_train = model_exp
    
    print(f"\n⏸️  Pausing for 5 seconds...")
    time.sleep(5)
    
    print(f"\n{'#'*70}")
    print(f"# PHASE 3/3: AGGRESSIVE")
    print(f"{'#'*70}")
    model_aggr = run_phase(game_name, episodes_aggressive, 'aggressive', model_train)
    models['aggressive'] = model_aggr
    
    # Final summary
    print(f"\n\n{'='*70}")
    print(f"🏆 TRAINING COMPLETED")
    print(f"{'='*70}")
    print(f"  Game: {game_name}")
    print(f"  Total episodes: {total_episodes}")
    print()
    print(f"  Generated models:")
    
    for phase, model_path in models.items():
        if model_path:
            size_mb = os.path.getsize(model_path) / (1024 * 1024) if os.path.exists(model_path) else 0
            print(f"  ✅ {phase.upper():12s}: {model_path} ({size_mb:.1f} MB)")
        else:
            print(f"  ❌ {phase.upper():12s}: Not generated")
    
    final_model = models.get('aggressive') or models.get('training') or models.get('exploration')
    
    if final_model:
        print(f"\n🎯 Recommended model:")
        print(f"   {final_model}")
        print(f"\n📹 Record gameplay:")
        print(f"   python src/reports/record_gameplay.py --model {final_model} --game {game_name}")
    
    print(f"\n📁 Files:")
    game_dir = project_root / 'results' / 'models' / 'individual_games' / game_folder
    if game_dir.exists():
        print(f"   results/models/individual_games/{game_folder}/")
        for f in sorted(game_dir.iterdir()):
            if f.is_file():
                size_kb = f.stat().st_size / 1024
                print(f"     {f.name} ({size_kb:.1f} KB)")
    
    print(f"\n✅ Ready!")
    print("=" * 70)


if __name__ == '__main__':
    main()