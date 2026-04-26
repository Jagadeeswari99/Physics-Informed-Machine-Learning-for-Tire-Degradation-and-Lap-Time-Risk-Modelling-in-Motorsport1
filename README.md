# Machine Learning-Based Tire Degradation and Lap Time Performance Analysis in Motorsport

## Project Overview

This research project investigates tire degradation patterns and their impact on lap time performance in motorsport using machine learning. 
We employ a synthetic dataset informed by real Formula 1 telemetry (via FastF1) to train interpretable models that predict lap times 
and identify key tire/driving performance factors. The work bridges data science and motorsport engineering through reproducible, 
modular code aligned with academic research standards.

## Project Structure

- **data/** — Raw telemetry samples, synthetic datasets, and processed features
- **src/** — Modular analysis pipeline (data extraction, generation, engineering, training, evaluation)
- **results/** — Figures and metric tables for publication
- **paper/** — Publication-ready output artifacts

## Key Constraints

- Synthetic data for model training; FastF1 used only for validation
- Focus on interpretability (tree-based models preferred)
- Python 3.12 environment
- Each stage independently runnable with clear documentation
