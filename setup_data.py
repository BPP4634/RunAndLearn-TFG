#!/usr/bin/env python3
"""
Setup script to update data.json files for all supported games.
Adds missing variables needed by RunAndLearn (x, y, boss_health, etc.)

Usage:
    python setup_data.py
    # or automatically after pip install -e .
"""

import json
import os
import sys
from pathlib import Path


# ============================================================================
# Game configurations: variables to ADD to each game's data.json
# ============================================================================

GAME_UPDATES = {
    "SuperMarioWorld-Snes-v0": {
        "add": {
            "absolute_x_screen": {
                "address": 109,     # 0x006D - current screen
                "type": "|u1"
            },
            "x_position_on_screen": {
                "address": 134,     # 0x0086 - x on current screen
                "type": "|u1"
            },
            "fade_level": {
                "address": 3502,    # 0x0DAE - fade in/out
                "type": "|u1"
            },
            "x": {
                "address": 148,     # Player X position
                "type": "|u1"
            },
            "y": {
                "address": 150,     # Player Y position
                "type": "|u1"
            },
            "status": {
                "address": 8261056, # Power-up status
                "type": "|u1"
            },
        },
        "note": "Adding complementary variables."
    },
    
    "SonicTheHedgehog2-Genesis-v0": {
        "add": {
            "act": {
                "address": 16776721,  # Already exists, keep for reference
                "type": "|u1"
            },
            "lives": {
                "address": 16776722,  # Already exists
                "type": "|u1"
            },
            "rings": {
                "address": 16776736,  # Already exists
                "type": ">u2"
            },
        },
        "note": "Sonic already has all needed variables. No changes required."
    },
    
    "MegaMan2-Nes-v0": {
        "add": {
            "x": {
                "address": 1120,      # Already exists
                "type": "|u1"
            },
            "y": {
                "address": 1184,      # Already exists
                "type": "|u1"
            },
            "boss_health": {
                "address": 1729,      # Already exists
                "type": "|u1"
            },
            "health": {
                "address": 1728,      # Already exists
                "type": "|u1"
            },
            "lives": {
                "address": 168,       # Already exists
                "type": "|u1"
            },
            "absolute_x_screen": {
                "address": 109,       # 0x006D - screen counter for X
                "type": "|u1"
            },
        },
        "note": "Adding screen counter for absolute X calculation."
    },
    
    "SuperCastlevaniaIV-Snes-v0": {
        "add": {
            "x": {
                "address": 1120,      # Player X position
                "type": "|u1"
            },
            "y": {
                "address": 1184,      # Player Y position
                "type": "|u1"
            },
            "boss_health": {
                "address": 8262644,   # Boss HP (same as health in data.json)
                "type": "<u2"
            },
            "absolute_x_screen": {
                "address": 109,       # 0x006D - screen counter
                "type": "|u1"
            },
        },
        "note": "Castlevania needs X/Y for navigation and boss_health for completion detection."
    },
}


def find_data_json_path(game_name):
    """Find the data.json path for a game in the Python environment."""
    possible_paths = [
        f"venv/lib/python3.12/site-packages/stable_retro/data/stable/{game_name}/data.json",
        f"venv/lib/python3.*/site-packages/stable_retro/data/stable/{game_name}/data.json",
    ]
    
    # Also try to find it using pip show
    import subprocess
    try:
        result = subprocess.run(
            [sys.executable, "-c", 
             f"import stable_retro; print(stable_retro.__path__[0])"],
            capture_output=True, text=True
        )
        retro_path = result.stdout.strip()
        data_path = Path(retro_path) / "data" / "stable" / game_name / "data.json"
        if data_path.exists():
            return data_path
    except:
        pass
    
    # Search in common locations
    import site
    for site_dir in site.getsitepackages():
        data_path = Path(site_dir) / "stable_retro" / "data" / "stable" / game_name / "data.json"
        if data_path.exists():
            return data_path
        
        data_path = Path(site_dir) / "retro" / "data" / "stable" / game_name / "data.json"
        if data_path.exists():
            return data_path
    
    return None


def update_data_json(game_name, config):
    """Update a game's data.json with missing variables."""
    data_path = find_data_json_path(game_name)
    
    if data_path is None:
        print(f"  ❌ {game_name}: data.json not found")
        return False
    
    print(f"  📁 {data_path}")
    
    # Read current data
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    # Check what needs to be added
    if 'info' not in data:
        data['info'] = {}
    
    added = []
    skipped = []
    
    for var_name, var_config in config['add'].items():
        if var_name not in data['info']:
            data['info'][var_name] = var_config
            added.append(var_name)
        else:
            skipped.append(var_name)
    
    # Save if changes were made
    if added:
        # Create backup
        backup_path = str(data_path) + '.backup'
        if not os.path.exists(backup_path):
            import shutil
            shutil.copy2(data_path, backup_path)
            print(f"     💾 Backup: {backup_path}")
        
        with open(data_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"     ✅ Added: {', '.join(added)}")
    else:
        print(f"     ℹ️  Already complete")
    
    if skipped:
        print(f"     ⏭️  Skipped (exist): {', '.join(skipped)}")
    
    return True


def main():
    print("=" * 70)
    print("🔧 RunAndLearn - Data.json Setup")
    print("=" * 70)
    print()
    print("This script adds missing variables to game data.json files")
    print("needed for training (X, Y, boss_health, fade_level, etc.)")
    print()
    
    updated = 0
    failed = 0
    
    for game_name, config in GAME_UPDATES.items():
        print(f"\n🎮 {game_name}:")
        print(f"   {config['note']}")
        
        if update_data_json(game_name, config):
            updated += 1
        else:
            failed += 1
    
    print(f"\n{'='*70}")
    print(f"✅ Setup complete: {updated} updated, {failed} failed")
    print(f"{'='*70}")
    
    if failed > 0:
        print("\n⚠️  Some games could not be updated.")
        print("   Make sure the ROMs are imported:")
        print("   python -m retro.import roms/")
    
    print()


if __name__ == '__main__':
    main()