#!/usr/bin/env python3
"""Plot training curves from .log and .pt history files."""

import matplotlib.pyplot as plt
import numpy as np
import glob
import os
import re
import torch
import argparse
from pathlib import Path


def parse_log_file(log_path):
    """Parse a training log file to extract scores."""
    scores = []
    game_name = "Unknown"
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    match = re.search(r'Game:\s+(.+)', content)
    if match:
        game_name = match.group(1).strip()
    
    match = re.search(r'Phase:\s+(.+)', content)
    phase = match.group(1).strip().capitalize() if match else "unknown"
    
    in_scores_section = False
    for line in content.split('\n'):
        if 'SCORES' in line and '─' in content.split('\n')[content.split('\n').index(line) - 1]:
            in_scores_section = True
            continue
        
        if in_scores_section:
            if line.strip().startswith('─') or line.strip() == '':
                continue
            if 'Best score' in line or 'Final score' in line or 'Avg score' in line:
                break
            
            match = re.search(r'Episode\s+\d+:\s+([\d\.\-]+)', line)
            if match:
                scores.append(float(match.group(1)))
    
    return game_name, phase, scores


def parse_history_file(history_path):
    """Parse a .pt history file to extract scores."""
    try:
        data = torch.load(history_path, map_location='cpu', weights_only=False)
        
        if 'scores' in data:
            game = data.get('game', 'Unknown')
            phase = data.get('phase', 'unknown').capitalize()
            return game, phase, data['scores']
        
        return None, None, []
    except Exception as e:
        print(f"  ⚠️ Could not load {history_path}: {e}")
        return None, None, []


def plot_training_curves(data_dict, title="Training Curves", output_path=None, 
                        max_episodes=None, max_score=None, log_scale=False,
                        filter_outliers=None):
    """
    Plot training curves from a dictionary of {label: scores}.
    
    Args:
        data_dict: Dict mapping labels to lists of scores
        title: Plot title
        output_path: Where to save the plot
        max_episodes: Only show first N episodes
        max_score: Cap Y-axis at this value
        log_scale: Use symlog scale (linear below 1000, log above)
        filter_outliers: Hide scores above this value, show them as stars instead
    """
    plt.figure(figsize=(14, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(data_dict))))
    
    for i, (label, scores) in enumerate(data_dict.items()):
        if not scores:
            continue
        
        plot_scores = scores[:max_episodes] if max_episodes else scores
        
        if max_episodes and len(scores) > max_episodes:
            display_label = f"{label} (first {max_episodes})"
        else:
            display_label = label
        
        color = colors[i % len(colors)]
        
        if filter_outliers:
            # Split into "normal" and "outlier" scores
            normal_idx = []
            normal_val = []
            outlier_idx = []
            outlier_val = []
            
            for j, s in enumerate(plot_scores):
                if s < filter_outliers:
                    normal_idx.append(j)
                    normal_val.append(s)
                else:
                    outlier_idx.append(j)
                    outlier_val.append(s)
            
            # Normal scores: thin solid line
            if normal_val:
                plt.plot(normal_idx, normal_val, alpha=0.5, linewidth=0.8, 
                        color=color)
            
            # Outlier scores: scatter stars
            if outlier_val:
                plt.scatter(outlier_idx, outlier_val, alpha=0.8, s=20, 
                          marker='*', color=color, zorder=5,
                          label=f"{display_label} (★ completed)")
            
            # Moving average of normal scores only
            if len(normal_val) >= 5:
                window = min(20, max(2, len(normal_val) // 5))
                avg = np.convolve(normal_val, np.ones(window)/window, mode='valid')
                avg_idx = normal_idx[window - 1:]
                plt.plot(avg_idx, avg, linewidth=2, color=color, 
                        label=f"{display_label} (avg{window})")
            
        else:
            # Raw scores (thin transparent)
            plt.plot(plot_scores, alpha=0.2, linewidth=0.5, color=color)
            
            # Moving average (thick solid)
            window = min(20, max(2, len(plot_scores) // 10))
            if len(plot_scores) >= window:
                avg = np.convolve(plot_scores, np.ones(window)/window, mode='valid')
                plt.plot(range(window - 1, len(plot_scores)), avg, linewidth=2, 
                        color=color, label=f"{display_label} (avg{window})")
            else:
                plt.plot(plot_scores, linewidth=2, color=color, 
                        label=f"{display_label} ({len(plot_scores)} eps)")
    
    plt.xlabel('Episode')
    
    if log_scale:
        plt.yscale('symlog', linthresh=1000)
        plt.ylabel('Score (symlog: linear < 1000, log > 1000)')
    else:
        plt.ylabel('Score')
    
    plt.title(title)
    
    # Only show legend if there are labels
    handles, labels = plt.gca().get_legend_handles_labels()
    if labels:
        plt.legend(loc='upper left')
    
    plt.grid(True, alpha=0.3)
    
    # Set Y-axis limits
    if max_score:
        visible_min = float('inf')
        for label, scores in data_dict.items():
            s = scores[:max_episodes] if max_episodes else scores
            if filter_outliers:
                s = [x for x in s if x < filter_outliers]
            if s:
                visible_min = min(visible_min, min(s))
        
        bottom = min(0, visible_min * 1.1) if visible_min != float('inf') else -1000
        plt.ylim(bottom=bottom, top=max_score)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150)
        print(f"✅ Saved: {output_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot training curves from logs')
    parser.add_argument('--max-episodes', type=int, default=None,
                       help='Only show the first N episodes (default: all)')
    parser.add_argument('--max-score', type=float, default=None,
                       help='Cap the Y-axis at this score value (e.g., 50000)')
    parser.add_argument('--log-scale', action='store_true',
                       help='Use symlog scale (linear below 1000, log above)')
    parser.add_argument('--filter-outliers', type=float, default=None,
                       help='Show scores above this as stars instead of lines (e.g., 5000)')
    parser.add_argument('--input', type=str, default=None,
                       help='Specific log or history file to plot')
    args = parser.parse_args()
    
    print("📈 TRAINING CURVE PLOTTER")
    print("=" * 60)
    if args.max_episodes:
        print(f"  Max episodes: {args.max_episodes}")
    if args.max_score:
        print(f"  Max score: {args.max_score}")
    if args.log_scale:
        print(f"  Scale: symlog")
    if args.filter_outliers:
        print(f"  Filter outliers above: {args.filter_outliers}")
    print()
    
    all_data = {}
    
    if args.input:
        # Single file mode
        if args.input.endswith('.log'):
            game, phase, scores = parse_log_file(args.input)
            if scores:
                all_data[f"{game} ({phase})"] = scores
        elif args.input.endswith('.pt'):
            game, phase, scores = parse_history_file(args.input)
            if scores:
                all_data[f"{game} ({phase})"] = scores
    else:
        # Search mode
        log_files = glob.glob("results/logs/*.log")
        if not log_files:
            log_files = glob.glob("*.log")
        
        history_files = glob.glob("results/models/individual_games/**/*_history.pt", recursive=True)
        
        print(f"Found {len(log_files)} log files and {len(history_files)} history files")
        print()
        
        # Parse log files
        for log_file in sorted(log_files):
            try:
                game, phase, scores = parse_log_file(log_file)
                if scores:
                    label = f"{game} ({phase})"
                    all_data[label] = scores
                    print(f"  ✅ {os.path.basename(log_file)}: {len(scores)} episodes")
            except Exception as e:
                print(f"  ⚠️ {log_file}: {e}")
        
        # Parse history files
        for hist_file in sorted(history_files):
            try:
                game, phase, scores = parse_history_file(hist_file)
                if scores:
                    label = f"{game} ({phase})"
                    if label not in all_data:
                        all_data[label] = scores
                        print(f"  ✅ {os.path.basename(hist_file)}: {len(scores)} episodes")
            except Exception as e:
                print(f"  ⚠️ {hist_file}: {e}")
    
    print()
    
    if not all_data:
        print("No training data found.")
        print("\nRun training first to generate logs in results/logs/")
        return
    
    # Build filename suffix and title extra
    suffix_parts = []
    title_parts = []
    
    if args.max_episodes:
        suffix_parts.append(f"first{args.max_episodes}")
        title_parts.append(f"First {args.max_episodes} Episodes")
    if args.max_score:
        suffix_parts.append(f"cap{int(args.max_score)}")
        title_parts.append(f"Capped at {int(args.max_score)}")
    if args.log_scale:
        suffix_parts.append("symlog")
        title_parts.append("Symlog Scale")
    if args.filter_outliers:
        suffix_parts.append(f"noout{int(args.filter_outliers)}")
        title_parts.append(f"Outliers > {int(args.filter_outliers)} as ★")
    
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    title_extra = " (" + ", ".join(title_parts) + ")" if title_parts else ""
    
    # Plot all together
    print(f"Plotting {len(all_data)} datasets...")
    plot_training_curves(
        all_data,
        f"Training Curves - All Games{title_extra}",
        f"results/plots/training_curves_all{suffix}.png",
        max_episodes=args.max_episodes,
        max_score=args.max_score,
        log_scale=args.log_scale,
        filter_outliers=args.filter_outliers,
    )
    
    # Plot per game
    games = {}
    for label, scores in all_data.items():
        game = label.split(' (')[0] if ' (' in label else label
        if game not in games:
            games[game] = {}
        games[game][label] = scores
    
    for game, data in games.items():
        game_clean = game.replace(' ', '_').replace('-', '_')
        plot_training_curves(
            data,
            f"Training Curves - {game}{title_extra}",
            f"results/plots/training_curves_{game_clean}{suffix}.png",
            max_episodes=args.max_episodes,
            max_score=args.max_score,
            log_scale=args.log_scale,
            filter_outliers=args.filter_outliers,
        )
    
    print("\n✅ All plots saved in results/plots/")


if __name__ == '__main__':
    main()