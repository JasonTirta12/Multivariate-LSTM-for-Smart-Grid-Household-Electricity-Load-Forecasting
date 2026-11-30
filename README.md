# Multivariate LSTM for Smart-Grid & Household Electricity Load Forecasting

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow%2FKeras-LSTM-orange.svg)](https://www.tensorflow.org/)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow.svg)](https://colab.research.google.com/)

A sequence-modeling project using a **Long Short-Term Memory (LSTM)** neural network to forecast short-term household electricity demand from multi-channel meter readings in Google Colab.

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Case Description](#2-case-description)
- [3. Data Description](#3-data-description)
- [4. Performance Analysis](#4-performance-analysis)

---

## 1. Introduction

Accurate short-term electricity load forecasting underpins modern power grid stability, renewable integration, and automated energy management. Unlike static tabular prediction, electricity demand evolves as a continuous time series shaped by recurring daily habits, appliance duty cycles, and gradual baseline shifts.

This project demonstrates how a **multivariate LSTM** captures temporal dependencies across multiple electrical measurements to predict the next hour's active power draw (`Global_active_power`). All data ingestion, preprocessing, model training, and evaluation are designed to run end-to-end in a standard Google Colab notebook.

### Key Objectives

- Formulate hourly household power forecasting as a supervised sequence-to-one learning problem.
- Clean and resample raw high-frequency meter logs into consistent hourly time steps without future data leakage.
- Train an LSTM model over multi-feature look-back windows and evaluate forecast error in physical units (`kW`).

---

## 2. Case Description

### Problem Statement

Residential electricity consumption fluctuates sharply across morning routines, daytime lulls, and evening peak hours. Distributed energy resources—such as home battery storage, smart thermostats, and electric vehicle chargers—rely on short-horizon load forecasts to schedule charging or discharging and reduce peak-demand strain.

### Modeling Approach

- **Input representation:** A sliding window of `look_back = 24` consecutive hours across `7` electrical and sub-metering features, producing input tensors of shape `(samples, 24, 7)`.
- **Target variable:** Next-hour `Global_active_power` (in kilowatts, `kW`).
- **Why LSTM:** Standard feed-forward networks treat each lag independently, while vanilla RNNs can struggle with longer multi-hour patterns and vanishing gradients. LSTM memory cells and gates regulate information flow across the 24-hour window.
- **Train/Test Protocol:** Data is split chronologically (`80%` train, `20%` test) to mirror real-world forward forecasting. `MinMaxScaler` is fitted strictly on the training slice before transforming the test slice.

---

## 3. Data Description

### Dataset Source

- **Name:** Individual Household Electric Power Consumption Dataset
- **Source:** UCI Machine Learning Repository (`00235/household_power_consumption.zip`)
- **Raw Granularity & Span:** 2,075,259 one-minute records spanning December 2006 to November 2010 (approximately 47 months).

### Feature Schema

| Feature | Unit | Role in Model | Description |
| :--- | :--- | :--- | :--- |
| `Global_active_power` | `kW` | Input & Target (`idx = 0`) | Household global minute-averaged active power |
| `Global_reactive_power` | `kVAR` | Input | Household global minute-averaged reactive power |
| `Voltage` | `V` | Input | Minute-averaged circuit voltage |
| `Global_intensity` | `A` | Input | Household global minute-averaged current intensity |
| `Sub_metering_1` | `Wh` | Input | Active energy for kitchen (dishwasher, oven, microwave) |
| `Sub_metering_2` | `Wh` | Input | Active energy for laundry room (washer, dryer, refrigerator, light) |
| `Sub_metering_3` | `Wh` | Input | Active energy for electric water heater and air conditioner |

### Preprocessing Pipeline

1. **Parsing & Missing Values:** Combine `Date` and `Time` into a sorted `datetime` index; parse `?` entries as `NaN` and coerce numeric columns.
2. **Hourly Resampling:** Aggregate 1-minute readings into hourly means (`1h`) to reduce noise, speed up Colab training, and align with a 24-hour look-back window.
3. **Gap Handling & Scaling:** Interpolate short time gaps (`interpolate(method="time")`), drop remaining missing rows, scale features to `[0, 1]` using training-set statistics, and invert predictions on `Global_active_power` back to `kW` for evaluation.

---

## 4. Performance Analysis

### Evaluation Metrics

Model accuracy on the held-out chronological test set is measured in original `kW` units using:

- **Root Mean Squared Error (`RMSE`):** Penalizes larger forecast errors more heavily, highlighting missed peak-load spikes.
- **Mean Absolute Error (`MAE`):** Measures average magnitude of hourly error in `kW` without squaring large deviations.

### Diagnostic Checks & Interpretation

- **Training vs. Validation Loss (`MSE`):** Inspect the training and validation loss curves across epochs to verify steady convergence without severe overfitting on scaled `[0, 1]` targets.
- **Visual Forecast Tracking:** Plot actual versus predicted `Global_active_power` over a 168-hour (7-day) test window to check whether the LSTM tracks daily cycles and peak transitions rather than smoothing into a flat baseline.
- **Known Limitations & Next Steps:**
  - Hourly averaging smooths brief sub-hour appliance spikes.
  - Adding calendar features (hour of day, day of week) or comparing against a naive persistence baseline (`y_hat[t] = y[t-1]`) helps verify genuine sequence value.
  - Tuning `look_back`, hidden units, dropout, or switching to a multi-step horizon can further adapt the model for operational scheduling.
