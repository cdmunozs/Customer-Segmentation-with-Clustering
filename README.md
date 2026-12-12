# Customer Segmentation with Clustering

> Unsupervised learning · K-Means · Hierarchical clustering · PCA · Python · Scikit-learn

Grouping wholesale customers by how they spend across product categories, checking how reliable the groups are, and turning them into segments with business actions.

---

## Key Findings

- **The customers do not form sharply separated groups.** Silhouette scores are 0.29 or lower, and the PCA plot shows a continuous cloud of customers. The segments are a useful way of cutting the data, not natural islands.
- **There is one robust segmentation: two segments.** It has the best silhouette (0.290), the largest jump in the dendrogram, the highest stability (ARI 0.996 across random starts and 0.956 on average when 20% of the customers are removed) and the best agreement between K-Means and hierarchical clustering (ARI 0.639).
  - **Fresh and frozen buyers** (252 customers, 57%): about half of their budget goes to fresh food, and 97% are Horeca (hotel, restaurant, café) customers.
  - **Household-goods buyers** (188 customers, 43%): they spend about 4 times more on milk, 5 times more on grocery and 14 times more on detergents and paper than the first segment, and 71% are Retail customers.
- **The segments partly reproduce the known sales channel** (ARI 0.514 with `Channel`). The new information is that 54 Horeca customers sit in the household-goods segment, as a hybrid group between the two channels.
- **A finer three-segment split exists but is less stable.** It separates "grocery and cleaning specialists" from "big all-category buyers", something `Channel` does not explain. Its stability is lower (ARI 0.709 across random starts, minimum 0.354), so it is treated as exploratory.
- **Preprocessing mattered.** The six spending columns were strongly right-skewed (skewness 2.56 to 11.15). A log transform brought them to between -1.58 and -0.22, and cut the share of customers flagged as outliers from 24.5% to 9.5%.

---

## Project Overview

**Goal:** group wholesale customers into segments based on how they spend, describe each segment in plain language, and propose a business action for each one.

**Questions the project answers**

1. Are there natural groups in the way customers spend?
2. How many segments make sense, and how reliable are they?
3. What makes each segment different, and what could the business do with that information?

**Workflow**

1. **Exploratory Data Analysis:** missing values, duplicates, skewness, outliers, correlations, and a first look at `Channel` and `Region`.
2. **Preprocessing:** log transform (`np.log1p`) and standardization of the six spending columns.
3. **Choosing k:** elbow method, silhouette score and cluster sizes for k = 2 to 10.
4. **K-Means** with the chosen k, with the cluster centers and the silhouette of each cluster.
5. **Hierarchical clustering** (Ward linkage) with a dendrogram, as a second opinion.
6. **Evaluation without labels:** PCA and t-SNE plots, and stability tests (different random starts, resampling, agreement between methods) for k = 2, 3 and 4.
7. **Profiling** the clusters in real spending amounts, separating *size* from *mix*, and comparing them with `Channel` and `Region`.
8. **Segments and business actions**, and a conclusion with limitations.

---

## Data

| Field | Detail |
|---|---|
| Dataset | Wholesale Customers (UCI Machine Learning Repository) |
| Records | 440 customers, 8 columns |
| Quality | No missing values, no duplicated rows, no zeros in the spending columns |
| File | `data/wholesale_customers.csv` |

| Column | Meaning |
|---|---|
| `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen` | Annual spending (monetary units) on each product category |
| `Channel` | 1 = Horeca (hotel, restaurant, café), 2 = Retail |
| `Region` | 1 = Lisbon, 2 = Oporto, 3 = Other |

Only the six spending columns are used to build the clusters. `Channel` and `Region` are category codes, so they are used afterwards to check and describe the clusters. The meaning of the codes was verified by matching the counts in the file with the dataset documentation (298 Horeca and 142 Retail; 77 Lisbon, 47 Oporto and 316 Other).

> **Source:** Cardoso, M. (2013). Wholesale customers [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5030X. See the dataset page for its terms of use.

---

## Methodology

- **Why a log transform:** all six columns are strongly right-skewed (a few very large customers), and K-Means and hierarchical clustering are distance-based. After `np.log1p` the skewness is between -1.58 and -0.22. No customers were removed, since outliers affected 24.5% of them before the transform.
- **Why standardization:** `StandardScaler` gives every category the same weight in the distances.
- **No train/test split:** there are no labels to predict, so the data is clustered as a whole. Quality is judged by separation (silhouette), stability and interpretability.
- **Choosing k:** silhouette is highest at k = 2 (0.290) and k = 3 (0.259) and falls to a flat plateau of about 0.19 to 0.20 for k = 4 to 10. The elbow plot shows no sharp bend, and the dendrogram has a very large final merge (35.2 vs. 24.5 for the next one).
- **Stability tests:** the ARI (adjusted Rand index) compares two clusterings while ignoring the arbitrary cluster numbers. It was computed between the reference K-Means solution and (a) 30 solutions from single random starts, (b) 30 solutions on random 80% subsamples, and (c) hierarchical clustering.

---

## Results

### Choosing and checking k

| k | Silhouette | ARI random starts (mean / min) | ARI resampling (mean / min) | ARI vs. hierarchical |
|---|---:|---|---|---:|
| 2 | 0.290 | 0.996 / 0.991 | 0.956 / 0.795 | 0.639 |
| 3 | 0.259 | 0.709 / 0.354 | 0.919 / 0.344 | 0.449 |
| 4 | 0.188 | 0.750 / 0.359 | 0.727 / 0.370 | 0.398 |

For k = 3, 14 of 30 single random starts ended in a different solution (ARI below 0.8), while 11 of 30 reached the reference inertia. The eight most different runs had an inertia of 1,580 to 1,620 vs. 1,553 for the reference: poorer local optima, but only about 2% to 4% worse, which is consistent with several almost equally good three-cluster partitions.

### Segments (k = 2, main solution)

| | A: Fresh and frozen buyers | B: Household-goods buyers |
|---|---|---|
| Customers | 252 (57.3%) | 188 (42.7%) |
| Median total annual spending | 19,745 | 35,222 |
| Median budget share | `Fresh` 53%, `Frozen` 12%, `Grocery` 12% | `Grocery` 33%, `Milk` 23%, `Fresh` 15%, `Detergents_Paper` 14% |
| Channel | 96.8% Horeca | 71.3% Retail (134) and 28.7% Horeca (54) |

Region does not distinguish the segments: every cluster is within a few percentage points of the overall split.

### Finer split (k = 3, exploratory)

Segment A stays almost identical (212 of its 252 customers form the new cluster of 213), and Segment B splits in two:

| | B1: Grocery and cleaning specialists | B2: Big all-category buyers |
|---|---|---|
| Customers | 80 (18%) | 147 (33%) |
| Median total annual spending | 27,484 | 45,833 |
| Profile | Very low `Fresh` and `Frozen` (index 0.18 and 0.25), highest `Detergents_Paper` (5.17) | Above the typical customer in all six categories, a balanced basket |
| Channel | 40% Horeca / 60% Retail | 38% Horeca / 62% Retail |

### Business actions (hypotheses to test with a pilot)

- **A: Fresh and frozen buyers:** focus on fresh and frozen supply (delivery reliability, freshness, volume discounts) and test a household-essentials bundle as a cross-sell.
- **B: Household-goods buyers:** volume pricing and recurring orders on grocery, milk and cleaning products, and a targeted offer for the hybrid Horeca accounts.
- **B1:** cross-sell fresh and frozen products with a trial offer. **B2:** treat as key accounts, with tiered discounts and churn monitoring.

---

## Visualizations in the Notebook

- Histograms of spending before and after the log transform, and boxplots before and after scaling.
- Correlation heatmaps before and after the log transform.
- Elbow and silhouette plots for k = 2 to 10, and the dendrogram.
- Heatmaps of the cluster centers and of the profile index (cluster median divided by the overall median).
- PCA and t-SNE plots colored by cluster.
- A stacked bar chart of the budget share per segment.

---

## Limitations and Future Work

**Limitations**

- The structure is weak: silhouette scores are 0.29 or lower, and the customers form a continuous cloud. The segments are a way of cutting the data, and other reasonable choices could draw the lines differently.
- The data only has annual spending on six categories. There is no information on margins, order frequency, time trends or why customers buy, so the business actions are hypotheses to test, not proven recommendations.
- The two-segment solution partly restates the known sales channel (ARI 0.514 with `Channel`). The finer three-segment split adds information, but it is less stable.
- K-Means works best with roughly round, similar-sized groups, and the log transform changes what "similar" means (a 10 times difference counts the same at any level).
- 440 customers from one distributor, and an older dataset (its references date from 2011 to 2013), so the conclusions may not hold for other businesses or for current customers.

**Future work**

- Cluster separately on the budget *shares* (mix) and on total spending (size), because one of the finer clusters seems to be mostly a size effect.
- Test whether the results change when the 42 customers with outlier values are removed.

---

## Repository Structure

```text
Customer Segmentation/
│
├── data/
│   └── wholesale_customers.csv
│
├── Customer Segmentation with Clustering.ipynb
│
└── README.md
```

---

## How to Run

### Requirements

Python 3.10 or later (developed with Python 3.13) and Jupyter (for example in VS Code).

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy ipykernel
```

### Run the notebook

```bash
git clone https://github.com/cdmunozs/Customer-Segmentation-with-Clustering.git
cd "Customer Segmentation"
jupyter notebook
```

Open `Customer_Segmentation_with_Clustering.ipynb`, select a Python kernel with the libraries installed, and run the cells in order. The first data cell loads the file from a public link and saves a local copy in `data/`.

---

## Tech Stack

- **Python:** main language.
- **Pandas and NumPy:** data manipulation.
- **Matplotlib and Seaborn:** visualization.
- **Scikit-learn:** scaling, K-Means, hierarchical clustering, PCA, t-SNE and evaluation metrics.
- **SciPy:** dendrogram and linkage.
- **Jupyter Notebook:** analysis and documentation.

---

## Author

Carlos Daniel Muñoz Sánchez

[GitHub](https://github.com/cdmunozs)

