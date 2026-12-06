# Part 3 — Keras: my notes

1. Sequential vs Functional API: when do you need the Functional API?
2. Output layer rules: fill the table (problem → neurons → activation → loss).
3. What does `from_logits=True` do, and why were the raw predictions negative?
4. GradientTape: what does `model.fit()` do for you that step 12 made you write?
5. Custom layer: what goes in `__init__`, `build`, `call`, `get_config`? Did PowerLayer help?
6. Training tricks (step 15): paste your four accuracies and explain the ranking.
7. Regularization (step 16): which fix gave the best validation accuracy?
