# Project 12 - Customer Segmentation for a D2C Beauty Brand

Segment beauty customers with **PCA + t-SNE + K-Means**, validate the
segments against the data's hidden personas, and mine the **referral
network** (networkx) for champion customers worth activating per segment.

SaaS project from the MIT Professional Education
"Applied AI and Data Science Program".

## What this project answers

1. How many behaviorally distinct customer groups does this base contain,
   and what defines each one?
2. Do the clusters match the personas the (simulated) brand believes it
   has - and does visualization (PCA vs t-SNE) agree?
3. Which customers are referral champions per segment, not just globally?

## Assumptions

- No real CRM was available, so `data/customers.csv` and
  `data/referrals.csv` are **synthetic demo data** (1,200 customers,
  1,600 referral edges, seed 42) with four hidden personas.
- Segmentation operates on standardized behavioral features; demographics
  enter only as `age`.
- K-Means with k chosen from inertia/silhouette plus business
  interpretability; t-SNE (perplexity 30) is used for visualization only,
  never as the clustering space.
- Referral edges are treated as an undirected graph; betweenness is
  sampled (k=300 sources) for scalability.

## Folder structure

```
project_12_beauty_customer_segmentation/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py               # runs the full analysis + saves charts
│   ├── generate_data.py      # recreates the synthetic datasource
│   └── segmentation.py       # PCA, k-choice, clustering, t-SNE, network
├── data/
│   ├── customers.csv
│   ├── referrals.csv
│   └── DATA_DOCUMENTATION.md
├── notebook/
│   └── beauty_customer_segmentation.ipynb
└── outputs/                  # charts created by main.py
```

## Install prerequisites

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Python program

```bash
python src/main.py
```

Console output: PCA variance, k-choice table, cluster profiles, ARI
validation against the hidden personas, segment sizes, referral-network
statistics, and centrality by segment - each with an observation. Five
charts in `outputs/`: `pca_variance.png`, `clusters_pca_tsne.png`,
`referral_network.png`, `centrality_by_segment.png`, `choose_k.png`.

## Run the notebook

```bash
jupyter notebook notebook/beauty_customer_segmentation.ipynb
```

## Optional: recreate the data

```bash
python src/generate_data.py
```

## Key observations (what the output means)

- **PCA compresses honestly**: the first 4 of 8 components carry 84% of
  variance (49.6% in PC1) - the eight behaviors are correlated persona
  signatures, so dimensionality reduction costs little information.
- **k=4 is a judgment call, not a metric win**: silhouette actually peaks
  at k=2 (0.380 vs 0.331 at k=4) - the raw geometry splits on one
  spend/frequency axis. K=4 is chosen because the four personas are the
  actionable segments, and the hidden-label check supports it: **ARI 0.924
  at k=4, the best over k=2..8** - clustering recovers the generating
  personas almost exactly.
- **Segments in numbers**: deal seekers 354 (discount response 0.87),
  trend explorers 312 (adoption 0.89, youngest at 26), lapsed 277 (276
  days since last order), loyal premium 257 ($604/yr, 26 days recency).
  Profiles match their names, which is the acceptance test.
- **Referral influence is segment-ownable**: 26% of referral edges bridge
  segments; top-25 betweenness hubs are 9 loyal premium, 6 trend
  explorers, 6 deal seekers, 4 lapsed - loyal premium also has the highest
  mean degree (2.90). A champion program should recruit per segment, and
  the 26% bridges are where cross-segment referral can seed.
- **PCA and t-SNE show the same story at different resolutions**: PCA
  separates the spend axis cleanly; t-SNE reveals the trend-explorer /
  deal-seeker texture that linear PCs smear - visual agreement, but the
  clustering stays in the standardized feature space, not the t-SNE map.

## Improvements / next steps

- Validate k with stability checks (bootstrap resampling) and segment
  migration over time instead of a single snapshot.
- Add product-category mix and channel to make segments merchandisable.
- Score new customers into segments (predict on features, don't refit).
- Use directed referral attribution to measure champion conversion, not
  just centrality.
- Guard segment fairness: check that segments don't proxy protected
  attributes like age.
