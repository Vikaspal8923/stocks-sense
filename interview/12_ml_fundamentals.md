# Machine-Learning Fundamentals Used in StockSense

## What is overfitting?

Overfitting happens when a model learns training-specific noise instead of general patterns. It performs well on training data but poorly on unseen data. We reduce it with time-based validation, simpler baselines, regularization, dropout, and early stopping.

## What is data leakage?

Data leakage occurs when information that would not be available at prediction time influences training. In this project, fitting the scaler on validation or test data would be leakage, so it is fitted only on training data.

## Precision vs recall

- Precision: among predicted upward days, how many were actually upward?
- Recall: among actual upward days, how many did the model identify?

They can disagree. We report both along with F1 and ROC-AUC instead of relying only on accuracy.

## How does chronological validation work?

Earlier dates are used for training, a later period for validation, and the latest period for final testing. This approximates deployment, where the model predicts future observations.

## Why is feature scaling needed?

Scaling puts numeric features into comparable ranges. It is particularly useful for Logistic Regression and neural networks. The same fitted scaler must be reused during inference.

## How does a Random Forest work?

A Random Forest trains many decision trees on different samples and feature subsets, then combines their predictions. It can learn nonlinear relationships and does not require feature scaling, which makes it a useful tabular comparison model.

## How does a BiLSTM help here?

An LSTM processes a sequence while retaining useful information from earlier time steps. A bidirectional LSTM reads the supplied window in both directions. In this project the window contains past observations only; it does not include future test rows.

## What is gradient descent?

Gradient descent updates model parameters in the direction that reduces the loss. The optimizer repeatedly calculates gradients from batches and applies updates until training stops.

## What is regularization?

Regularization discourages overly complex models. Examples include L1/L2 penalties, dropout, early stopping, and limiting tree complexity. The purpose is better generalization, not simply a lower training loss.

## Interview advice

Connect each definition to this project. For example, do not only define leakage; explain that StockSense fits each scaler on the training period and reuses it for later periods.
