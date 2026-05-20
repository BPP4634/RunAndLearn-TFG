# Platformer Runner - Multi-Game Reinforcement Learning Agent

A reinforcement learning agent capable of playing multiple platformer games using a shared architecture with game-specific heads.

## Features

- **Multi-game training**: Train simultaneously on Sonic, Mario, Mega Man, and more
- **Transfer learning**: Test generalization to unseen platformer games
- **Unified action space**: Common action interface across different consoles
- **Modular architecture**: Shared encoder + game-specific heads
- **Comprehensive evaluation**: Benchmarking and visualization tools

## Project Structure

```
RunAndLearn/
├── config/
│   └── categories/
│       └── platformer.yaml              # Game configurations and action mappings
├── src/
│   ├── core/                            # Core engine
│   │   ├── dqn_agent.py                 # DQN Agent (CNN + Q-Network)
│   │   ├── game_wrappers.py             # Gymnasium wrappers
│   │   ├── multi_game_trainer.py        # Main trainer with curriculum learning
│   │   └── reward_functions.py          # Game-specific reward functions
│   ├── training/                        # Training scripts
│   │   ├── reinforcement_learning.py    # Train single game, single phase
│   │   ├── curriculum_learning.py       # Train all 3 phases automatically
│   │   └── transfer_learning.py         # Transfer learning to new games
│   ├── aux/                             # Auxiliary tools
│   │   ├── play_any_game.py             # Play manually and test detections
│   │   ├── play_as_agent.py             # Play and see rewards in real-time
│   │   └── test_all_buttons.py          # Diagnose button mappings
│   └── reports/                         # Reporting and recording
│       ├── record_gameplay.py           # Record gameplay with live preview
│       ├── auto_record_best.py          # Record episodes, keep completions
│       ├── plot_training_curves.py      # Plot training history
│       └── plot_experiment_comparison.py         # Comparing experiments
├── results/
│   ├── models/
│   │   ├── checkpoints/                 # Periodic checkpoints (every 500 eps)
│   │   ├── final_models/                # Final model for each phase
│   │   └── individual_games/            # Complete history per game
│   ├── videos/
│   │   └── auto/                        # Auto-recorded level completions
│   └── logs/                            # Training logs (.log files)
├── roms/                                # Game ROMs
├── venv/                                # Virtual environment
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

```bash
# Clone repository
git clone https://github.com/BPP4634/RunAndLearn-TFG.git
cd RunAndLearn-TFG

# Create a virtual enviroment called "venv" (it's not compulsory but a good practice nonetheless)
python3 -m venv venv

# Activate virtual enviroment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure roms variables
python setup_data.py

# Import your ROMs (you must provide your own)
python -m retro.import roms

# Train the agent

    # Train Sonic with default episodes (200+300+500)
    python src/training/curriculum_learning.py --game SonicTheHedgehog2-Genesis-v0

    # Train Mario with custom episodes
    python src/training/curriculum_learning.py --game SuperMarioWorld-Snes-v0 --episodes 200,300,500

    # Train MegaMan with fewer episodes
    python src/training/curriculum_learning.py --game MegaMan2-Nes-v0 --episodes 150,250,400

    # Single Phase Training

        # Phase 1: EXPLORATION (gentle rewards, lots of exploration)
        python -m src.training.reinforcement_learning --game MegaMan2-Nes-v0 --episodes 200 --phase exploration

        # Phase 2: TRAINING (balanced rewards, moderate penalties)
        python -m src.training.reinforcement_learning --game MegaMan2-Nes-v0 --episodes 300 --phase training --load results/models/final_models/MegaMan2_Nes_exploration_XXXXXXXX_XXXXXX_final.pt

        # Phase 3: AGGRESSIVE (speedrun focus, high penalties)
        python -m src.training.reinforcement_learning --game MegaMan2-Nes-v0 --episodes 500 --phase aggressive --load results/models/final_models/MegaMan2_Nes_training_XXXXXXXX_XXXXXX_final.pt

    # Transfer learning
    # Merge Sonic + Mario + MegaMan knowledge for Castlevania
    python src/training/transfer_learning.py --sonic results/models/final_models/SonicTheHedgehog2_Genesis_aggressive_XXXXXXXX_XXXXXX_final.pt --mario results/models/final_models/SuperMarioWorld_Snes_aggressive_XXXXXXXX_XXXXXX_final.pt --megaman results/models/final_models/MegaMan2_Nes_aggressive_XXXXXXXX_XXXXXX_final.pt --episodes 500 --phase exploration

# Record speedruns
python src/reports/record_gameplay.py --model results/models/final_models/SonicTheHedgehog2_Genesis_aggressive_XXXXXXXX_XXXXXX_final.pt --game SonicTheHedgehog2-Genesis-v0 --output results/videos/sonic_gameplay.mp4 --max-steps 15000

# Auto-Record Best Episodes (keep only completions)
# Run 50 episodes, save only level completions
python src/reports/auto_record_best.py --model results/models/final_models/SonicTheHedgehog2_Genesis_aggressive_XXXXXXXX_XXXXXX_final.pt --game SonicTheHedgehog2-Genesis-v0

# Generate reports
python src/reports/visualize_results.py
python src/reports/plot_training_curves.py --history results/models/individual_games/SonicTheHedgehog2_Genesis/SonicTheHedgehog2_Genesis_aggressive_XXXXXXXX_XXXXXX_history.pt