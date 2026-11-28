#!/usr/bin/env python3
"""
Visualize Configuration Robustness Evaluation Results

Creates a simple bar chart showing success rates across configurations.
"""

import json
import sys
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results(results_file):
    """Load results from JSON file"""
    with open(results_file, 'r') as f:
        return json.load(f)


def plot_success_rates(data, output_file):
    """Create bar chart of success rates across all configurations"""
    configs = []
    success_rates = []
    colors = []
    
    # Extract data from results section
    for result in data['results']:
        config_name = result['config_name']
        success_rate = result['success_rate']
        
        configs.append(config_name.replace('_', '\n'))  # Split for better display
        success_rates.append(success_rate)
        
        # Color code by performance
        if success_rate >= 90:
            colors.append('#2ecc71')  # Green - Excellent
        elif success_rate >= 75:
            colors.append('#3498db')  # Blue - Good
        elif success_rate >= 60:
            colors.append('#f39c12')  # Orange - Fair
        elif success_rate >= 50:
            colors.append('#e67e22')  # Dark Orange - Poor
        else:
            colors.append('#e74c3c')  # Red - Very Poor
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(configs, success_rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate:.1f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax.set_title('Policy Robustness Across Joint Range Configurations', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    plt.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_results.py <results_file.json> [output_file.png]")
        print("\nExample:")
        print("  python visualize_results.py config_eval_results/config_robustness_results_20260114_134400.json")
        print("  python visualize_results.py results.json output.png")
        sys.exit(1)
    
    results_file = Path(sys.argv[1])
    
    # Determine output file
    if len(sys.argv) > 2:
        output_file = Path(sys.argv[2])
    else:
        output_dir = results_file.parent / 'plots'
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / 'success_rates.png'
    
    if not results_file.exists():
        print(f"Error: File not found: {results_file}")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print("Configuration Robustness Evaluation - Visualization")
    print(f"{'='*70}")
    print(f"Loading results from: {results_file}")
    
    # Load data
    data = load_results(results_file)
    
    # Generate plot
    print("Generating visualization...")
    plot_success_rates(data, output_file)
    
    print(f"\n{'='*70}")
    print("✓ Visualization generated successfully!")
    print(f"{'='*70}")
    print(f"\nPlot saved to: {output_file}\n")


if __name__ == "__main__":
    main()
