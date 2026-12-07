#!/usr/bin/env python3
"""
Simple script to run the breathing simulation (no plotting required).

Usage:
    python run_simulation_simple.py
"""

import sys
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
    
    # Display sample data
    print(f"\n{'='*60}")
    print("SAMPLE DATA (first 10 points)")
    print(f"{'='*60}")
    print(f"{'Time (s)':<12} | {'Time (min)':<12} | {'Flow (L/s)':<12} | {'Label'}")
    print("-" * 50)
    for i in range(min(10, len(time))):
        print(f"{time[i]:<12.3f} | {time[i]/60:<12.3f} | {airflow[i]:<12.6f} | {'Abnormal' if labels[i] else 'Normal'}")
    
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
    print("\nTo visualize the data, install matplotlib and run:")
    print("  pip install matplotlib")
    print("  python run_simulation.py")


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

