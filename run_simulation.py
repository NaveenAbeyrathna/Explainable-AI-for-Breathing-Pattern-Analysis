#!/usr/bin/env python3
"""
Standalone script to run the breathing simulation.

Usage:
    python run_simulation.py
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from simulations.simulation_1hr_breathing import BreathingSimulator, generate_ground_truth_labels


def main():
    """Run the simulation and display results."""
    # Create simulator
    print("Initializing Breathing Simulator...")
    simulator = BreathingSimulator(fs=100.0)
    
    # Generate data
    print("Generating 1-hour breathing simulation...")
    time, airflow, ground_truth = simulator.generate_1hr_breathing(
        noise_level=0.05,
        seed=42
    )
    
    # Generate ground truth labels
    labels = generate_ground_truth_labels(time, ground_truth)
    
    # Print summary
    print(f"\n{'='*60}")
    print("SIMULATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total duration: {time[-1] / 60:.1f} minutes ({len(time):,} samples)")
    print(f"Sampling rate: {simulator.fs} Hz")
    print(f"\nGround Truth Segments:")
    print(f"{'Pattern':<12} | {'Time (min)':<15} | {'Mean TV (L)':<12} | {'Rate (bpm)':<10}")
    print("-" * 60)
    for _, segment in ground_truth.iterrows():
        time_range = f"{segment['start_time']/60:5.1f}-{segment['end_time']/60:5.1f}"
        print(f"{segment['pattern']:<12} | {time_range:<15} | {segment['mean_tv']:>10.3f} | {segment['breathing_rate']:>8.1f}")
    
    print(f"\nAnomaly labels: {labels.sum():,} abnormal samples out of {len(labels):,} ({100*labels.sum()/len(labels):.1f}%)")
    
    # Visualize
    print("\nGenerating visualization...")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Airflow signal
    axes[0].plot(time / 60, airflow, linewidth=0.5, alpha=0.7, color='blue')
    axes[0].axvline(x=20, color='orange', linestyle='--', alpha=0.7, linewidth=2, label='Shallow breathing starts (20 min)')
    axes[0].axvline(x=40, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Irregular breathing starts (40 min)')
    axes[0].set_xlabel('Time (minutes)', fontsize=12)
    axes[0].set_ylabel('Flow (L/s)', fontsize=12)
    axes[0].set_title('Simulated 1-Hour Breathing Pattern', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Ground truth labels
    axes[1].fill_between(time / 60, 0, labels, alpha=0.5, color='red', label='Abnormal (shallow/irregular)')
    axes[1].set_xlabel('Time (minutes)', fontsize=12)
    axes[1].set_ylabel('Anomaly Label', fontsize=12)
    axes[1].set_title('Ground Truth Anomaly Labels', fontsize=14, fontweight='bold')
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['Normal', 'Abnormal'])
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Optionally save data
    print(f"\n{'='*60}")
    save = input("Save data to CSV? (y/n): ").lower().strip()
    if save == 'y':
        import pandas as pd
        output_df = pd.DataFrame({
            'time': time,
            'airflow': airflow,
            'anomaly_label': labels
        })
        output_path = Path('data/processed/simulated_breathing_1hr.csv')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_path, index=False)
        print(f"✓ Data saved to {output_path}")
        print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
        print(f"  Rows: {len(output_df):,}")
    
    print("\nSimulation complete!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSimulation interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

