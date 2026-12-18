# Limitations and Future Work

## Current limitations

- The held-out test metrics are close to random.
- The data and features are historical and local; the application does not fetch live prices.
- The target ignores transaction timing, spread, slippage, taxes, and liquidity.
- A 0.5 probability threshold is only a simple classification rule.
- The 20-stock sample is not the complete Indian market.
- A single saved model can become stale as market behavior changes.

## Future improvements

1. Add walk-forward validation and periodic retraining.
2. Compare against explicit baselines such as always-up, always-down, and buy-and-hold.
3. Tune the decision threshold on validation data and keep the test set untouched.
4. Add market-index, sector, macroeconomic, and news features if reliable historical data is available.
5. Calibrate probabilities so a probability of 0.7 has a meaningful interpretation.
6. Add data freshness checks, drift monitoring, and model versioning.
7. Expose the inference function through FastAPI and package the service with Docker.
8. Add automated tests for feature calculations, scaling, sequence shapes, and inference failures.

## Interview answer

The main limitation is not the dashboard; it is predictive reliability. The current test results do not demonstrate a dependable edge. I would improve the validation design and feature coverage first, then consider model complexity only if a stronger baseline is established.
