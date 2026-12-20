# When Merged Video Tokens Lose the Count

A toy sweep on synthetic frame tokens showing how averaging k neighboring frames into one token changes repetition counts read from a self-similarity matrix, as a function of the ratio between k and the action period.

Inspired by Gupta et al., Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs (arXiv:2612.28588). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/token-merging-count-aliasing-8588/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of synthetic videos | 160 |
| Mean relative count error, merge factor 1 (no merging) | 0.0049 |
| Mean relative count error, merge factor 2 | 0.0046 |
| Mean relative count error, merge factor 4 | 0.0758 |
| Mean relative count error, merge factor 8 | 0.4504 |
| Mean relative count error, merge factor 16 | 0.8531 |
| Share of counts within one of truth, merge factor 1 | 1.0 |
| Share of counts within one of truth, merge factor 8 | 0.3563 |
| Mean relative count error, k/P below 0.4 | 0.0084 |
| Mean relative count error, k/P from 0.4 to 0.6 | 0.1095 |
| Mean relative count error, k/P above 0.6 | 0.8471 |

- In this toy run of 160 synthetic videos, light merging left the count almost intact. Mean relative count error was 0.005 at k=1 and k=2, and every count at k=1 was within one of the truth.
- Error grew as the merge factor rose. It was 0.076 at k=4, 0.450 at k=8 and 0.853 at k=16, where no count was within one of the truth.
- Grouped by the ratio of merge factor to period, mean relative error was 0.008 below 0.4, 0.110 from 0.4 to 0.6, and 0.847 above 0.6.
- The counter also failed to find a period more often with heavier merging. The share with a period found fell from 1.00 at k=4 to 0.35 at k=16.

## Limits

- All data is synthetic. The code generates simple 64-dimensional tokens (a static part, a periodic part and noise), not real video and not features from a real Video-LLM.
- The merging is plain average pooling and the counter is a simple peak pick on a self-similarity matrix. This is not a test of the paper's method and is not compared to any number in the paper.
- The run uses 8 periods with 20 seeds each, so the grouped numbers come from a small toy sample.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
