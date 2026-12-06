# Part 3 — Keras: my notes

1. Sequential vs Functional API: when do you need the Functional API?
2. Output layer rules: fill the table (problem → neurons → activation → loss).
3. What does `from_logits=True` do, and why were the raw predictions negative?
4. GradientTape: what does `model.fit()` do for you that step 12 made you write?
5. Custom layer: what goes in `__init__`, `build`, `call`, `get_config`? Did PowerLayer help?
6. Training tricks (step 15): paste your four accuracies and explain the ranking.
7. Regularization (step 16): which fix gave the best validation accuracy?
8. L1 vs L2 (step 16): what share of weights did L1 push to ~0? How could you use that to shrink a model?
9. Imbalanced data (step 16): shirt recall with and without `class_weight`. Why is accuracy misleading here?
