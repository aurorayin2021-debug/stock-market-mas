---
name: stock-relationship
description: Retrieve and interpret anonymized relationships between a target stock and its peers. Use when the Relation Agent needs to obtain or explain a relationship table based on standard transfer entropy, lagged correlations, and recent peer returns.
---

# Stock Relationship Calculation Skill — Standard Transfer Entropy

## Tool
Call `get_relation_evidence` when available. The program supplies calculation settings and executes the tool; if evidence is already provided, use it directly.

## Calculation
1. Use the 505 market sessions ending on the trading day before prediction. Calculate 504 daily close-to-close returns for each stock with a complete window.
2. For each candidate B and target A, calculate H(A current | A past) minus H(A current | A past, B past), using one trading-day lag. The estimator uses 10 bins, base-2 logarithms, and smoothing.
3. Calculate the correlation between B's lagged return and A's current return. Rank candidates by standard transfer entropy and select the top five.
4. Include each selected stock's most recent pre-prediction trading-day return in the relationship table. Transfer entropy does not indicate the price direction or establish causation.

When available, the tool response includes the selected peers' news and technical reports for the same prediction window. It identifies those reports by the same aliases as the table.

The tool uses the calculation code in [scripts/transfer_entropy.py](scripts/transfer_entropy.py).
