# General ML Project Interview Stages

This document is the reusable interview structure for the StockSense project. At each development stage, we will implement the work, understand the decisions, record evidence, and prepare answers to the related questions.

## 1. Project overview

Typical questions:

- Tell me about your project.
- What problem does it solve?
- Why did you choose this project?
- What is the final outcome?

What we must explain:

- The problem in simple language
- The project objective
- The input and output
- The users or practical value
- A short end-to-end summary

## 2. Problem definition

Typical questions:

- Is this classification, regression, clustering, recommendation, NLP, or computer vision?
- What is the input?
- What is the target or output?
- Who would use the system?
- What business or practical value does it provide?

What we must explain:

- Formal problem type
- Target definition
- Success criteria
- Important assumptions

## 3. Dataset

Typical questions:

- Where did the data come from?
- How large is the dataset?
- What does one row represent?
- What are the important columns?
- Is the target balanced?
- Are there missing values, duplicates, or outliers?
- How did you divide the data?

What we must explain:

- Source and license
- Dataset shape and schema
- Unit of observation
- Target distribution
- Data-quality findings
- Reason for selecting the dataset

## 4. Data preprocessing

Typical questions:

- How did you clean the data?
- How did you handle missing values?
- How did you encode categorical data?
- Did you scale the features?
- How did you handle outliers?
- How did you prevent data leakage?
- Why did you choose that preprocessing method?

What we must explain:

- Every cleaning step
- The order of transformations
- Which steps were fit only on training data
- Why the preprocessing is appropriate

## 5. Exploratory data analysis

Typical questions:

- What patterns did you find?
- Which features were important?
- Did you find correlations?
- Was there class imbalance?
- Did EDA influence your modeling decisions?

What we must explain:

- Important charts and observations
- Relationship between features and target
- Data problems discovered through EDA
- Decisions changed because of EDA

## 6. Feature engineering

Typical questions:

- Which features did you create?
- Why did you create them?
- Which features were most useful?
- Did you remove any features?
- How did you verify that the new features helped?

What we must explain:

- Feature definitions
- Calculation logic
- Domain reasoning
- Leakage checks
- Feature-selection decisions

## 7. Model selection

Typical questions:

- Which models did you try?
- Why did you choose the final model?
- What was the baseline?
- Why not use another algorithm?
- What assumptions does the model make?
- How did you tune hyperparameters?

What we must explain:

- Baseline model
- Candidate models
- Strengths and weaknesses
- Selection criteria
- Hyperparameter decisions

## 8. Training process

Typical questions:

- What was the train/validation/test split?
- Did you use cross-validation?
- What loss function did you use?
- Which optimizer did you use?
- How did you handle overfitting?
- Did you use regularization, dropout, early stopping, or class weights?

What we must explain:

- Training strategy
- Validation strategy
- Reproducibility settings
- Overfitting controls
- Hardware or runtime considerations

## 9. Evaluation

Typical questions:

- Which metrics did you use?
- Why were those metrics appropriate?
- What was your final result?
- How did the model compare with the baseline?
- Did you evaluate on unseen data?
- What types of errors did the model make?

What we must explain:

- Metric definitions
- Final test results
- Baseline comparison
- Error analysis
- Generalization evidence

## 10. Deployment and architecture

Typical questions:

- How does the complete system work?
- How does a new input reach the model?
- How are preprocessing and the model saved?
- Did you create an API or dashboard?
- How would you deploy it?
- How would you monitor the model?

What we must explain:

- End-to-end architecture
- Training flow
- Inference flow
- Saved artifacts
- Deployment approach
- Monitoring and retraining plan

## 11. Challenges and design decisions

Typical questions:

- What was the hardest part?
- What technical problem did you face?
- What alternatives did you consider?
- What trade-offs did you make?
- What would you change if you rebuilt the project?

What we must explain:

- Real problems encountered
- Options considered
- Final decisions and reasons
- Accuracy, complexity, cost, and maintainability trade-offs

## 12. Limitations and future improvements

Typical questions:

- What are the limitations?
- Where can the model fail?
- Does it generalize to new data?
- What would you improve with more time?
- What additional data or models would help?

What we must explain:

- Known limitations
- Important assumptions
- Risks and failure cases
- Realistic future improvements

## 13. Individual contribution

Typical questions:

- What exactly did you implement?
- Which part was yours?
- How did you collaborate?
- What did you learn?
- Can you explain the code you wrote?

What we must explain:

- Our actual work
- Files or components implemented
- Problems personally solved
- Concepts learned

## 14. Machine-learning fundamentals

Interviewers may connect the project to general questions:

- What is overfitting?
- What is data leakage?
- What is the difference between precision and recall?
- How does cross-validation work?
- How do tree-based models work?
- Why is feature scaling needed?
- How does gradient descent work?
- What is regularization?

We will prepare these fundamentals when they become relevant to a project decision.

## How we will use this structure

For every project stage:

1. Discuss the stage and possible decisions.
2. Implement the agreed work.
3. Inspect the actual results.
4. Record the final facts and decisions in the stage notesheet.
5. Prepare interview questions and answers for that stage.

The final project should be explainable at three levels:

- 30-second summary
- 2–3-minute technical overview
- 10–15-minute detailed explanation
