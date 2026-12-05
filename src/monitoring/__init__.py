"""Monitoring: log every prediction, compare live inputs with the training data.

prediction_log  every prediction in a SQLite file (inputs, output, model version)
drift           input profiles and the population stability index (PSI)
health          OK / WATCH / ACT / INSUFFICIENT status per mode
replay          send clean products through the app's service (simulated traffic)
"""
