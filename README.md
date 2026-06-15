AI-Driven Ground Station System for Satellite Health Monitoring, Anomaly Detection, and Fault Diagnosis

• Overview:
This project presents an AI-powered Ground Station system designed to monitor satellite health, detect anomalies, and diagnose faults using telemetry data.
The system analyzes multivariate telemetry streams from satellite subsystems and automatically:
Detects abnormal behavior
Identifies the affected subsystem
Generates actionable alerts for operators
Supports future integration with real-time Ground Station environments
The project was developed using the ESA Mission 1 Satellite Telemetry Dataset.

• Problem Statement:
Traditional satellite monitoring relies heavily on manual inspection and predefined thresholds.

•Challenges include:
Large volumes of telemetry data
Difficulty detecting subtle anomalies
Delayed fault identification
Increased operator workload
An intelligent monitoring system is required to improve mission reliability and reduce response time.

• Dataset
ESA Mission 1 Dataset
Features:
76 Telemetry Channels
Multiple Satellite Subsystems
Labeled Anomaly Events
Multivariate Time-Series Data
Subsystems included:
Subsystem 1
Subsystem 3
Subsystem 5
Subsystem 6

• Project Pipeline:
Raw Telemetry Data
        ↓
Timestamp Alignment
        ↓
Resampling (90 sec)
        ↓
Missing Value Handling
        ↓
Robust Scaling
        ↓
Sliding Window Generation
        ↓
Transformer Autoencoder
        ↓
Anomaly Detection
        ↓
Feature Extraction
        ↓
Random Forest Classifier
        ↓
Subsystem Diagnosis

• Development Journey:
Phase 1
Single-channel anomaly detection
Small telemetry samples
Initial Autoencoder experiments
Phase 2
Multi-channel analysis (5 channels)
Correlation analysis
Feature engineering
Phase 3
Full ESA dataset
76 telemetry channels
Transformer-based anomaly detection

• Model Architecture:
Anomaly Detection
Transformer Autoencoder

Architecture:

Input Window (64 × 76)
        ↓
Input Projection
        ↓
Positional Encoding
        ↓
Transformer Encoder
        ↓
Latent Bottleneck
        ↓
Transformer Decoder
        ↓
Reconstruction Layer
        ↓
Reconstruction Error
        ↓
Anomaly Decision

•Why Transformer Autoencoder?

Captures long-term temporal dependencies
Handles multivariate telemetry efficiently
Better representation learning compared to traditional Autoencoders
Fault Diagnosis
Random Forest Classifier

•Input:
Extracted anomaly features

•Output:
Subsystem Identification

•Possible predictions:
Subsystem 1
Subsystem 3
Subsystem 5
Subsystem 6

• Results
Anomaly Detection Performance
Metric	Value
F1 Score	0.4435
AUC-ROC	0.6420

•Evaluation
Precision-Recall Optimization
Reconstruction Error Analysis
Confusion Matrix
ROC Curve


• Deployment Concept
Satellite
      ↓
Telemetry Stream
      ↓
Ground Station
      ↓
AI Detection Engine
      ↓
Transformer Autoencoder
      ↓
Anomaly Alert
      ↓
Diagnosis Module
      ↓
Random Forest
      ↓
Subsystem Identification
      ↓
Operator Dashboard Deployment Concept
Satellite
      ↓
Telemetry Stream
      ↓
Ground Station
      ↓
AI Detection Engine
      ↓
Transformer Autoencoder
      ↓
Anomaly Alert
      ↓
Diagnosis Module
      ↓
Random Forest
      ↓
Subsystem Identification
      ↓
Operator Dashboard
