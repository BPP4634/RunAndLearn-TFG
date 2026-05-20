#!/usr/bin/env python3
"""
Plot training curves comparing multiple experiments from a folder.
Designed for hyperparameter comparison experiments.

Usage:
    python src/reports/plot_experiment_comparison.py --folder results/logs/eps_decay/
    python src/reports/plot_experiment_comparison.py --folder results/logs/ --pattern "Mario.*aggressive"
    python src/reports/plot_experiment_comparison.py --folder results/logs/ --filter-outliers 5000
"""

import matplotlib.pyplot as plt
import numpy as np
import glob
import os
import re
import argparse
from pathlib import Path


def parse_log_file(log_path):
    """Parse a training log file to extract scores and metadata."""
    scores = []
    metadata = {
        'game': 'Unknown',
        'phase': 'Unknown',
        'timestamp': 'Unknown',
        'episodes': 0,
        'best_score': 0,
        'completions': 0,
        'deaths': 0,
    }
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Extract metadata
    match = re.search(r'Game:\s+(.+)', content)
    if match:
        metadata['game'] = match.group(1).strip()
    
    match = re.search(r'Phase:\s+(.+)', content)
    if match:
        metadata['phase'] = match.group(1).strip()
    
    match = re.search(r'Timestamp:\s+(\d{8}_\d{6})', content)
    if match:
        metadata['timestamp'] = match.group(1)
    
    match = re.search(r'Episodes:\s+(\d+)', content)
    if match:
        metadata['episodes'] = int(match.group(1))
    
    match = re.search(r'Best score:\s+([\d\.\-]+)', content)
    if match:
        metadata['best_score'] = float(match.group(1))
    
    match = re.search(r'Completed:\s+(\d+)/(\d+)', content)
    if match:
        metadata['completions'] = int(match.group(1))
    
    match = re.search(r'Deaths:\s+(\d+)/(\d+)', content)
    if match:
        metadata['deaths'] = int(match.group(1))
    
    # Extract scores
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
    
    return scores, metadata

def plot_experiment_comparison(data_dict, title, output_path, 
                               max_episodes=None, filter_outliers=None,
                               max_score=None, show_legend=True):
    """
    Plot multiple experiments on the same graph for comparison.
    """
    n_experiments = len(data_dict)
    
    fig = plt.figure(figsize=(18, 12))
    ax1 = plt.subplot(2, 1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, n_experiments)))
    summary_data = []
    
    for i, (exp_name, exp_data) in enumerate(data_dict.items()):
        scores = exp_data['scores']
        metadata = exp_data['metadata']
        
        if not scores:
            continue
        
        plot_scores = scores[:max_episodes] if max_episodes else scores
        color = colors[i % len(colors)]
        short_name = exp_name[:50] + '...' if len(exp_name) > 50 else exp_name
        
        if filter_outliers:
            normal_idx, normal_val = [], []
            outlier_idx, outlier_val = [], []
            
            for j, s in enumerate(plot_scores):
                if s < filter_outliers:
                    normal_idx.append(j)
                    normal_val.append(s)
                else:
                    outlier_idx.append(j)
                    outlier_val.append(s)
            
            if normal_val:
                ax1.plot(normal_idx, normal_val, alpha=0.4, linewidth=0.8, color=color)
            
            if outlier_val:
                ax1.scatter(outlier_idx, outlier_val, alpha=0.9, s=30, 
                          marker='*', color=color, zorder=5, edgecolors='black',
                          linewidth=0.5)
            
            if len(normal_val) >= 5:
                window = min(20, max(2, len(normal_val) // 5))
                avg = np.convolve(normal_val, np.ones(window)/window, mode='valid')
                avg_idx = normal_idx[window - 1:]
                ax1.plot(avg_idx, avg, linewidth=2.5, color=color, 
                        label=f"{short_name}")
        else:
            ax1.plot(plot_scores, alpha=0.15, linewidth=0.5, color=color)
            
            window = min(20, max(2, len(plot_scores) // 10))
            if len(plot_scores) >= window:
                avg = np.convolve(plot_scores, np.ones(window)/window, mode='valid')
                ax1.plot(range(window - 1, len(plot_scores)), avg, linewidth=2.5, 
                        color=color, label=f"{short_name}")
        
        last_20_avg = np.mean(scores[-20:]) if len(scores) >= 20 else np.mean(scores)
        summary_data.append([
            short_name,
            len(scores),
            f"{max(scores):.0f}",
            f"{last_20_avg:.0f}",
            f"{metadata['completions']}/{metadata['episodes']}",
            f"{metadata['best_score']:.0f}",
        ])
    
    ax1.set_xlabel('Episode', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=16, fontweight='bold')
    ax1.set_title(title, fontsize=20, fontweight='bold', pad=15)
    
    if show_legend and len(data_dict) <= 8:
        ax1.legend(loc='upper left', fontsize=14, framealpha=0.9)
    elif show_legend:
        ax1.legend(loc='upper left', fontsize=12, framealpha=0.9, ncol=2)
    
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=14)
    
    if max_score:
        visible_min = float('inf')
        for exp_data in data_dict.values():
            s = exp_data['scores'][:max_episodes] if max_episodes else exp_data['scores']
            if filter_outliers:
                s = [x for x in s if x < filter_outliers]
            if s:
                visible_min = min(visible_min, min(s))
        
        bottom = min(0, visible_min * 1.1) if visible_min != float('inf') else -1000
        ax1.set_ylim(bottom=bottom, top=max_score)
    
    ax2 = plt.subplot(2, 1, 2)
    ax2.axis('off')
    
    if summary_data:
        columns = ['Experiment', 'Eps', 'Max Score', 'Avg Last 20', 
                   'Completions', 'Best']
        
        table = ax2.table(
            cellText=summary_data,
            colLabels=columns,
            cellLoc='center',
            loc='center',
            colWidths=[0.28, 0.06, 0.11, 0.13, 0.15, 0.11, 0.10]
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(16)
        table.scale(1, 2.5)
        
        for j in range(len(columns)):
            table[0, j].set_facecolor('#2c3e50')
            table[0, j].set_text_props(weight='bold', color='white', fontsize=18)
        
        for i in range(1, len(summary_data) + 1):
            for j in range(len(columns)):
                if i % 2 == 0:
                    table[i, j].set_facecolor('#ecf0f1')
                else:
                    table[i, j].set_facecolor('#ffffff')
                table[i, j].set_text_props(fontsize=16)
        
        ax2.set_title('Summary Statistics', fontsize=16, fontweight='bold', pad=20, loc='left')
    
    plt.tight_layout(pad=3.0)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Compare experiments from a folder')
    parser.add_argument('--folder', type=str, required=True,
                       help='Folder containing .log files to compare')
    parser.add_argument('--pattern', type=str, default='*.log',
                       help='File pattern to match (default: *.log)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for the plot')
    parser.add_argument('--max-episodes', type=int, default=None,
                       help='Only show first N episodes')
    parser.add_argument('--filter-outliers', type=float, default=None,
                       help='Show scores above this as stars (e.g., 5000)')
    parser.add_argument('--title', type=str, default=None,
                       help='Custom plot title')
    parser.add_argument('--max-score', type=float, default=None,
                   help='Cap the Y-axis at this score value')
    args = parser.parse_args()
    
    print("📊 EXPERIMENT COMPARISON PLOTTER")
    print("=" * 60)
    print(f"  Folder: {args.folder}")
    print(f"  Pattern: {args.pattern}")
    if args.max_episodes:
        print(f"  Max episodes: {args.max_episodes}")
    if args.filter_outliers:
        print(f"  Filter outliers above: {args.filter_outliers}")
    print()
    
    # Find log files
    search_path = os.path.join(args.folder, args.pattern)
    log_files = glob.glob(search_path)
    
    if not log_files:
        print(f"No log files found in {args.folder}")
        return
    
    print(f"Found {len(log_files)} log files:")
    
    # Parse all files
    all_data = {}
    for log_file in sorted(log_files):
        try:
            scores, metadata = parse_log_file(log_file)
            if scores:
                # Generate a readable name
                basename = os.path.basename(log_file).replace('.log', '')
                # Try to extract the variable part (e.g., eps_decay_100)
                exp_name = basename
                
                all_data[exp_name] = {
                    'scores': scores,
                    'metadata': metadata,
                }
                print(f"  ✅ {os.path.basename(log_file)}: {len(scores)} eps, "
                      f"Best={metadata['best_score']:.0f}, "
                      f"Completions={metadata['completions']}/{metadata['episodes']}")
        except Exception as e:
            print(f"  ⚠️ {log_file}: {e}")
    
    if not all_data:
        print("No data found.")
        return
    
    # Generate title
    if args.title:
        title = args.title
    else:
        folder_name = os.path.basename(args.folder.rstrip('/'))
        title = f"Experiment Comparison: {folder_name}"
    
    # Generate output path
    if args.output:
        output_path = args.output
    else:
        folder_name = os.path.basename(args.folder.rstrip('/'))
        os.makedirs('results/plots/experiments', exist_ok=True)
        suffix = ''
        if args.max_episodes:
            suffix += f'_first{args.max_episodes}'
        if args.filter_outliers:
            suffix += f'_noout{int(args.filter_outliers)}'
        output_path = f'results/plots/experiments/comparison_{folder_name}{suffix}.png'
    
    print(f"\nPlotting {len(all_data)} experiments...")
    plot_experiment_comparison(
        all_data, title, output_path,
        max_episodes=args.max_episodes,
        filter_outliers=args.filter_outliers,
        max_score=args.max_score,
    )
    
    print(f"\n✅ Comparison plot saved!")


if __name__ == '__main__':
    main()