# Shrimp Price Reconstruction and Forecasting in Brazil

This repository contains the data, code, and outputs used in the study “Reconstructing Brazilian Farmed Shrimp Export Prices: A Comparative Time-Series Modelling Approach”, which compares classical econometric models and machine learning approaches for time series reconstruction under data gaps.

#📌 Project Overview

The Brazilian shrimp farming sector plays an important role in domestic seafood markets, yet its export price series present substantial discontinuities, limiting empirical analysis and decision-making. This project evaluates the ability of different forecasting models to reconstruct missing export price observations and generate robust out-of-sample predictions.

#The study compares:

Classical time-series models: ARIMA and ARIMAX

Machine learning models: Feedforward Neural Networks (FF) and Long Short-Term Memory networks (LSTM)

All models are evaluated under a rolling-origin, expanding-window out-of-sample framework, ensuring strict separation between training and forecasting periods.

Results show that parsimonious ARIMAX models incorporating domestic wholesale prices as exogenous information outperform more complex neural network architectures, highlighting the importance of economically meaningful covariates in fisheries price modeling.
