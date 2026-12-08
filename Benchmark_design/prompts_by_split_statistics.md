# Detailed Statistics: `prompts_by_split.json`

## Overall

- Source file size: **988,526,279 bytes**
- Splits: **5** (`train_RL`, `test_RL`, `train_Reward`, `validation_Reward`, `test_Reward`)
- Task types: **2** (summarization and LQA)
- Unique retracted-paper titles represented: **499**
- Query records across splits and tasks: **23,455**
  - Summarization: **13,615**
  - LQA: **9,840**
- Prompt variants: **70,365** (three per query)
- Total prompt text: **969,016,348 characters**
- Missing prompt variants: **0**

## Per-Split / Task

Prompt lengths are characters and shown as `min / median / mean / max`. The `P1; P2; P3` column gives those statistics separately for each prompt variant. Similar-paper counts are per query record. Query and answer lengths are also in characters.

| Split | Task | Query records | Prompt variants | Unique titles | Similar papers/query (min / median / mean / max) | Prompt length P1; P2; P3 (min / median / mean / max) | Query length (min / median / mean / max) | Answer length (min / median / mean / max) |
|---|---|---:|---:|---:|---|---|---|---|
| train_RL | Summarization | 2,723 | 8,169 | 499 | 1 / 10 / 8.73 / 10 | 2,467 / 17,942 / 17,032.8 / 22,784; 2,607 / 18,079 / 17,186.2 / 22,972; 2,621 / 18,093 / 17,200.2 / 22,986 | 28 / 56 / 57.59 / 110 | N/A |
| train_RL | LQA | 1,968 | 5,904 | 492 | 1 / 9 / 8.18 / 10 | 2,579 / 16,975 / 16,171.9 / 22,809; 2,719 / 17,103 / 16,325.1 / 22,997; 2,733 / 17,117 / 16,339.1 / 23,011 | 84 / 193 / 202.45 / 416 | 83 / 205.5 / 209.08 / 426 |
| test_RL | Summarization | 2,723 | 8,169 | 499 | 1 / 10 / 8.64 / 10 | 2,533 / 17,750 / 16,892.2 / 23,072; 2,673 / 17,899 / 17,045.6 / 23,262; 2,687 / 17,913 / 17,059.6 / 23,276 | 28 / 56 / 57.59 / 110 | N/A |
| test_RL | LQA | 1,968 | 5,904 | 492 | 1 / 9 / 8.10 / 10 | 2,645 / 16,959 / 16,033.5 / 23,107; 2,785 / 17,112 / 16,186.7 / 23,297; 2,799 / 17,126 / 16,200.7 / 23,311 | 84 / 193 / 202.45 / 416 | 83 / 205.5 / 209.08 / 426 |
| train_Reward | Summarization | 2,723 | 8,169 | 499 | 2 / 12 / 10.43 / 12 | 4,401 / 21,344 / 20,148.5 / 26,616; 4,541 / 21,470 / 20,301.8 / 26,896; 4,555 / 21,484 / 20,315.8 / 26,910 | 28 / 56 / 57.59 / 110 | N/A |
| train_Reward | LQA | 1,968 | 5,904 | 492 | 2 / 11 / 9.79 / 12 | 4,513 / 20,260 / 19,110.7 / 26,749; 4,653 / 20,360.5 / 19,264.0 / 27,024; 4,667 / 20,374.5 / 19,278.0 / 27,038 | 84 / 193 / 202.45 / 416 | 83 / 205.5 / 209.08 / 426 |
| validation_Reward | Summarization | 2,723 | 8,169 | 499 | 1 / 4 / 3.52 / 4 | 2,163 / 8,286 / 7,933.2 / 10,486; 2,303 / 8,440 / 8,086.6 / 10,679; 2,317 / 8,454 / 8,100.6 / 10,693 | 28 / 56 / 57.59 / 110 | N/A |
| validation_Reward | LQA | 1,968 | 5,904 | 492 | 1 / 4 / 3.32 / 4 | 2,275 / 7,808.5 / 7,657.0 / 10,541; 2,415 / 7,982 / 7,810.2 / 10,734; 2,429 / 7,996 / 7,824.2 / 10,748 | 84 / 193 / 202.45 / 416 | 83 / 205.5 / 209.08 / 426 |
| test_Reward | Summarization | 2,723 | 8,169 | 499 | 1 / 4 / 3.40 / 4 | 2,405 / 8,133 / 7,723.0 / 11,376; 2,550 / 8,270 / 7,876.4 / 11,606; 2,564 / 8,284 / 7,890.4 / 11,620 | 28 / 56 / 57.59 / 110 | N/A |
| test_Reward | LQA | 1,968 | 5,904 | 492 | 1 / 3 / 3.17 / 4 | 2,436 / 7,626 / 7,401.2 / 11,552; 2,581 / 7,785.5 / 7,554.4 / 11,782; 2,595 / 7,799.5 / 7,568.4 / 11,796 | 84 / 193 / 202.45 / 416 | 83 / 205.5 / 209.08 / 426 |

The reward-training split has the largest similar-paper context (up to 12 similar papers/query); the validation and test reward splits contain up to 4. The reported unique-title counts are title values, so duplicate titles across different retracted-paper records count once.
