---
name: stock-relationship
description: Retrieve and interpret anonymized relationships between a target stock and its peers. Use when the Relation Agent needs to obtain or explain a relationship table based on standard transfer entropy, lagged correlations, and recent peer returns.
---

# Stock Relationship Calculation Skill — Standard Transfer Entropy

## Tool
Call `get_relation_evidence` when available. The program supplies calculation settings and executes the tool; if evidence is already provided, use it directly.

## Calculation
1. Align stocks by trading day within the configured historical window; calculate daily close-to-close returns.
2. For each candidate B and target A, calculate H(A current | A past) minus H(A current | A past, B past), using one trading-day lag. The estimator uses 10 bins, base-2 logarithms, and smoothing.
3. Calculate the correlation between B's lagged return and A's current return. Rank candidates by standard transfer entropy and select the top 30.
4. Include each selected stock's most recent pre-prediction trading-day return in the relationship table. Transfer entropy does not indicate the price direction or establish causation.

The tool uses the calculation code in [scripts/transfer_entropy.py](scripts/transfer_entropy.py).
