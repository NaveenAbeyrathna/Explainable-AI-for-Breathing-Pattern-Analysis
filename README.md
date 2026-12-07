# Explainable AI for Breathing Pattern Analysis

A research-grade pipeline for analyzing breathing patterns from respiratory airflow signals using Explainable AI (XAI) techniques. This project focuses on detecting abnormal breathing patterns and providing physiologically meaningful explanations.

## Project Overview

This repository implements a complete pipeline for:
1. **Signal preprocessing** of respiratory airflow data
2. **Breath segmentation** to identify individual breathing cycles
3. **Tidal volume extraction** from airflow signals
4. **Feature engineering** with physiologically meaningful features
5. **Anomaly detection** using machine learning models
6. **Explainable AI** to interpret model decisions

The pipeline is designed for research use and is suitable for:
- MSc thesis / final-year research projects
- AI-for-healthcare demonstrations
- Time-series analysis with explainable AI
- Respiratory pattern analysis studies

## Dataset

This project uses the **Respiratory Dataset from PEEP Study with Expiratory Occlusion**:
- **Location:** `respiratory-dataset-from-peep-study-with-expiratory-occlusion-1.0.0/`
- **Subjects:** 80 subjects (ProcessedData_Subject01.csv through ProcessedData_Subject80.csv)
- **Recording duration:** ~20 minutes per subject (~1198 seconds)
- **Sampling rate:** ~100 Hz
- **Key signals:**
  - `Flow [L/s]` - Primary airflow signal for analysis
  - `V_tidal [L]` - Pre-computed tidal volume (available for validation)
  - `Pressure [cmH2O]` - Pressure measurements
  - `Inspiratory Indicies` - Breath markers (optional for segmentation)

## Installation

### Requirements

- Python 3.9+
- Required packages (see `requirements.txt`)

### Setup

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the dataset is in the project root directory:
   - The dataset folder should be at: `respiratory-dataset-from-peep-study-with-expiratory-occlusion-1.0.0/`

## Project Structure

```
project_root/
├── data/
│   ├── raw/                    # Raw data location
│   └── processed/              # Processed data output
├── notebooks/
│   ├── 01_exploration.ipynb        # Data exploration
│   ├── 02_breath_segmentation.ipynb # Breath detection
│   ├── 03_tidal_volume.ipynb        # Tidal volume extraction
│   ├── 04_features.ipynb            # Feature engineering
│   ├── 05_anomaly_detection.ipynb   # Anomaly detection
│   └── 06_explainability.ipynb      # XAI explanations
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Dataset loading utilities
│   ├── preprocessing.py        # Signal preprocessing
│   ├── breath_detection.py     # Breath segmentation
│   ├── tidal_volume.py         # Tidal volume computation
│   ├── feature_engineering.py  # Feature extraction
│   ├── models.py               # Anomaly detection models
│   └── explainability.py       # XAI utilities
├── simulations/
│   └── simulation_1hr_breathing.py  # 1-hour breathing simulation
├── requirements.txt
└── README.md
```

## Usage

### Quick Start

1. **Data Exploration:**
   ```python
   from src.data_loader import load_subject_data
   from pathlib import Path
   
   dataset_path = Path("respiratory-dataset-from-peep-study-with-expiratory-occlusion-1.0.0/respiratory-dataset-from-peep-study-with-expiratory-occlusion-1.0.0")
   df = load_subject_data(1, dataset_path, use_precomputed_tv=True)
   print(f"Duration: {df.attrs['duration']:.2f} seconds")
   ```

2. **Full Pipeline (Single Subject):**
   ```python
   from src.data_loader import load_subject_data
   from src.preprocessing import filter_signal
   from src.breath_detection import detect_breaths
   from src.tidal_volume import compute_tidal_volume
   from src.feature_engineering import extract_features
   from src.models import BreathingAnomalyDetector
   
   # Load data
   df = load_subject_data(1, dataset_path)
   fs = df.attrs['sampling_rate']
   
   # Preprocess
   airflow_filtered = filter_signal(df['airflow'].values, fs=fs)
   
   # Detect breaths
   breaths_df = detect_breaths(airflow_filtered, fs=fs, method='zero_crossing')
   
   # Compute tidal volume
   tidal_volumes = compute_tidal_volume(airflow_filtered, breaths_df, fs=fs)
   
   # Extract features
   features_df = extract_features(
       tidal_volumes,
       breaths_df['start_time'].values,
       window_size=60.0,
       step_size=30.0,
       fs=fs
   )
   
   # Detect anomalies
   feature_cols = ['mean_tidal_volume', 'std_tidal_volume', 'cv_tidal_volume', 
                   'breathing_rate', 'ibi_variability']
   X = features_df[feature_cols].values
   detector = BreathingAnomalyDetector(contamination=0.1)
   detector.fit(X)
   predictions = detector.predict(X)
   ```

3. **Using Simulation:**
   ```python
   from simulations.simulation_1hr_breathing import BreathingSimulator
   
   simulator = BreathingSimulator(fs=100.0)
   time, airflow, ground_truth = simulator.generate_1hr_breathing(seed=42)
   
   # Use the same pipeline on simulated data
   ```

### Jupyter Notebooks

The recommended way to use this pipeline is through the provided Jupyter notebooks:

1. **01_exploration.ipynb** - Explore dataset structure and basic statistics
2. **02_breath_segmentation.ipynb** - Breath detection and segmentation
3. **03_tidal_volume.ipynb** - Tidal volume extraction and validation
4. **04_features.ipynb** - Feature engineering and analysis
5. **05_anomaly_detection.ipynb** - Model training and anomaly detection
6. **06_explainability.ipynb** - SHAP explanations and interpretation

Start Jupyter:
```bash
jupyter notebook
```

Then open the notebooks in order (01-06).

## Key Features

### Signal Preprocessing
- Bandpass filtering (0.05-2 Hz) to remove noise and drift
- DC component removal
- Optional normalization

### Breath Segmentation
- Zero-crossing detection (default)
- Peak/trough detection (alternative)
- Optional use of pre-computed inspiratory indices

### Tidal Volume Extraction
- Integration of airflow over breath cycles
- Validation against pre-computed values
- Support for inspiratory/expiratory separation

### Feature Engineering
Sliding window approach (60-second windows, 30-second steps) with features:
- Mean tidal volume
- Standard deviation of tidal volume
- Coefficient of variation
- Breathing rate (breaths/min)
- Inter-breath interval variability
- Inspiration/Expiration ratio (I:E ratio)

### Anomaly Detection Models
1. **Isolation Forest** (baseline)
   - Fast, unsupervised
   - Good for baseline comparisons
   
2. **LSTM Autoencoder** (temporal modeling)
   - Captures temporal patterns
   - Reconstruction error for anomaly scoring

### Explainable AI
- **SHAP values** for feature importance
- **Reconstruction error attribution** (for autoencoders)
- **Physiological interpretation** of anomalies:
  - Decreased tidal volume → "Shallow breathing detected"
  - Increased variability → "Irregular breathing pattern"
  - Altered I:E ratio → "Respiratory instability"

## Simulation

The project includes a 1-hour breathing simulation for pipeline validation:

- **Segment 1 (0-20 min):** Normal breathing (TV ~500ml, 12-18 bpm)
- **Segment 2 (20-40 min):** Shallow breathing (TV ~250ml)
- **Segment 3 (40-60 min):** Irregular breathing (variable TV and rate)

The simulation provides ground truth labels for validation.

## Analysis Approaches

1. **Single-subject analysis:** Deep dive into one subject's 20-minute recording
2. **Multi-subject analysis:** Aggregate features across subjects, detect inter-subject anomalies
3. **Simulation validation:** Use 1-hour simulation to validate pipeline before applying to real data

## Expected Outputs

### Visualizations
- Raw vs filtered airflow signals
- Breath segmentation overlay
- Tidal volume trends (20-minute for real data, 1-hour for simulation)
- Anomaly score timelines
- SHAP feature importance plots

### Key Results
- AI correctly identifies abnormal segments
- Explanations align with simulated/known physiology
- Personalized breathing behavior captured
- Reproducible and well-documented pipeline

## Notes

- **Recording duration:** Real dataset recordings are ~20 minutes, while the simulation generates 1-hour data for full pipeline validation
- **Unsupervised approach:** No labels required - the project is fully unsupervised
- **Research-grade:** Designed for reproducibility and research use

## Dependencies

- numpy, scipy, pandas
- matplotlib, seaborn
- scikit-learn
- torch (PyTorch)
- shap
- jupyter, ipykernel

See `requirements.txt` for specific versions.

## License

This project is for research and educational purposes. Please refer to the dataset license for data usage terms.

## Citation

If you use this code in your research, please cite appropriately and acknowledge the dataset source.

## Contributing

This is a research project. For questions or issues, please open an issue in the repository.

## Authors

Created for MSc/Research project in Medical Systems Engineering.

