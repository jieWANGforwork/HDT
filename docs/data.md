# Replay buffer format

The HDT loaders read session sequences from pandas pickle files. Use the
[dataset directory layout](../data/README.md) and the filenames listed in the
[configuration table](../data/processed/MANIFEST.md).

## Required Columns

The training loaders expect pandas pickle files with these columns:

- Common: `userID`, `sessionID`, `itemsID`, `actionsID`
- Novelty objective: `user_nov_rtgs`, `nov_reward`, `nov_intra`
- Diversity objective: `user_div_rtgs`, `div_scores`, `div_rtgs`
- Multi-objective HDT: all novelty and diversity columns above

`itemsID` and `actionsID` are fixed-length item-id sequences. The padding item
id is `item_num`, where `item_num = len(item_data.csv)`.

## Reward construction

Use [the reward functions](../src/hdt/datasets/rewards.py) to prepare
the return columns for the chosen objective.

- `compute_novelty_returns` computes the novelty returns.
- `compute_diversity_returns` computes the diversity returns.
