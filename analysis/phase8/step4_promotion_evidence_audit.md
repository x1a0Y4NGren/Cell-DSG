# Isolating list-to-DSG promotion latency

The distribution experiment on SIFT-100K with Zipf-0.90 attributes recorded
one promotion in each of batches 1, 2, and 4 for every repeat. Its maintenance
records time whole batches of 5,000 insertions. They identify how many
promotions occurred in each batch but cannot identify a promotion's latency.

The promotion benchmark times the production insertion path with the default
threshold of 64 points. Each repetition starts the target cell with 60 points
and measures insertions through 72 points. The transition is expected only on
the 63-to-64 insertion. Figure 2c reports separate timing summaries for
ordinary list insertion, the promotion, and insertion into the promoted DSG.
