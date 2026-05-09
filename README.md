# Reddit10K Graph Analysis — Project Documentation

## Overview

This project analyzes the **Reddit10K** dataset — a collection of graphs representing discussion threads on Reddit. Each graph represents a single thread, where nodes are users and edges represent interactions between them. The label classifies each thread as either **Discussion (1)** or **Non-Discussion (0)**.

---

## Output Folder Structure

```
project_code.ipynb # Project code from task 1-7
enviroment.yml    # Exported environment from conda 
output/
├── task-1/       # Visualization of the largest & smallest graphs
├── task-2/       # Network metrics table for all graphs
├── task-3/       # Correlation between network size and attributes
├── task-4/       # Discussion vs Non-Discussion comparison
├── task-5/       # Classification using Degree Distribution features
├── task-6/       # Classification using alternative feature representations
├── task-7/       # Graph Embeddings via Karate Club
└── task-8/       # (Final summary / report)
```

---

## Task 1 — Load Data & Exploratory Visualization

### Description

This task loads all raw data from the JSON and CSV files, constructs a list of NetworkX graph objects, and performs exploratory visualization by identifying the largest and smallest graphs, detecting communities, and plotting the degree distribution of each.

### Libraries Used

| Library | Purpose |
|---|---|
| `json` | Read `graphs.json` containing the edge list of each graph |
| `networkx (nx)` | Build and manipulate graph objects |
| `pandas (pd)` | Read `target.csv` containing classification labels |
| `matplotlib.pyplot` | Plot graphs and degree distributions |
| `networkx.algorithms.community` | Community detection via Label Propagation |

### Custom Functions

**`get_communities(G)`**
- **Input:** A NetworkX Graph object `G`
- **Method:** Applies `label_propagation_communities()` — a label propagation algorithm that clusters nodes by iteratively spreading community labels through edges
- **Output:** Dictionary `{node_id: community_id}` — maps each node to its assigned community ID
- **Purpose:** Assigns a color to each node when drawing the graph, making community structure visually apparent

**`plot_communities(G, community_dict, title)`**
- **Input:** Graph `G`, community dictionary, plot title
- **Method:** Uses `nx.spring_layout(seed=42)` for deterministic node positioning; draws with `nx.draw_networkx()` colored by community using the `tab10` colormap
- **Output:** PNG file saved to `output/task-1/{title}.png`
- **Purpose:** Visualizes the community structure within a Reddit thread graph

**`plot_degree_distribution(G, title)`**
- **Input:** Graph `G`, plot title
- **Method:** Collects the degree of every node, then plots a 20-bin histogram using `plt.hist()`
- **Output:** PNG file saved to `output/task-1/{title}_degree.png`
- **Purpose:** Reveals the connectivity distribution of the graph — typically follows a power-law in social networks

### Files Generated

- `output/task-1/output.txt` — total number of graphs, sample edges, largest/smallest graph info
- `output/task-1/Communities_in_Largest_Thread.png`
- `output/task-1/Communities_in_Smallest_Thread.png`
- `output/task-1/Largest_Thread.png` — degree distribution of the largest graph
- `output/task-1/Smallest_Thread.png` — degree distribution of the smallest graph

---

## Task 2 — Compute Network Characteristics

### Description

This task computes a comprehensive set of structural network metrics for **all 10,000 graphs** in the dataset, then saves the results to an Excel file for use in subsequent tasks.

### Libraries Used

| Library | Purpose |
|---|---|
| `numpy (np)` | Compute averages, handle NaN for disconnected graphs |
| `networkx (nx)` | Compute all network metrics |
| `pandas (pd)` | Aggregate results into a DataFrame and export to Excel |

### Metrics Computed

| Metric | NetworkX Function | Description |
|---|---|---|
| `num_nodes` | `G.number_of_nodes()` | Number of nodes (network size) |
| `num_edges` | `G.number_of_edges()` | Number of edges |
| `diameter` | `nx.diameter(G)` | Graph diameter (only for connected graphs; otherwise NaN) |
| `clustering_max/min/avg` | `nx.clustering(G)` | Clustering coefficient — measures how tightly nodes cluster together |
| `degcent_max/min/avg` | `nx.degree_centrality(G)` | Degree centrality — importance based on number of connections |
| `closecent_max/min/avg` | `nx.closeness_centrality(G)` | Closeness centrality — how close a node is to all others in the network |

### Files Generated

- `output/task-2/reddit_thread_metrics.xlsx` — table of 10,000 rows × 13 columns containing all computed metrics

---

## Task 3 — Correlation Between Network Size and Metrics

### Description

This task computes the **Pearson correlation coefficient** between network size (`num_nodes`) and the average value of each network metric, then plots a multi-line chart to visualize how each attribute varies with network size.

### Libraries Used

| Library | Purpose |
|---|---|
| `scipy.stats.pearsonr` | Compute Pearson r and p-value |
| `pandas.DataFrame.groupby` | Group graphs by `num_nodes`, compute mean/std |
| `matplotlib.pyplot` | Draw the multi-line plot |

### Method

1. **Groupby:** Group `df_metrics` by `num_nodes`, compute `mean` and `std` for each metric
2. **Pearson r:** For each metric, compute `pearsonr(num_nodes, metric_mean)` — NaN values are dropped before computing
3. **Visualization:** Plot 4 lines on a single chart, one per metric, with x-axis = number of nodes

### Pearson Formula

$$r = \frac{\sum_{i=1}^{N}(n_i - \bar{n})(X_i - \bar{X})}{\sqrt{\sum_{i=1}^{N}(n_i - \bar{n})^2 \cdot \sum_{i=1}^{N}(X_i - \bar{X})^2}}$$

### Files Generated

- `output/task-3/output.txt` — correlation results table (attribute, pearson_r, p_value)
- `output/task-3/correlation_results.csv` — same content in CSV format
- `output/task-3/Variation_of_Attributes_with_Network_Size.png` — multi-line plot

---

## Task 4 — Discussion vs Non-Discussion Comparison

### Description

This task splits the dataset into two groups based on the classification label — **Discussion (label=1)** and **Non-Discussion (label=0)** — then performs a separate correlation analysis for each group to identify structural differences between the two types of threads.

### Libraries Used

| Library | Purpose |
|---|---|
| `scipy.stats.pearsonr` | Compute Pearson correlation per group |
| `pandas` | Filter data by label, groupby, compute mean |

### Custom Functions

**`corr_summary(subset)`**
- **Input:** `subset` — a filtered portion of `df_metrics` for one label group
- **Method:** Groupby `num_nodes` → compute mean → for each metric, compute `pearsonr` (skipped if fewer than 2 valid data points)
- **Output:** DataFrame with columns `attribute`, `r` (Pearson r), `p` (p-value)
- **Purpose:** Reveals whether Discussion and Non-Discussion threads exhibit different structural patterns as network size increases

### Files Generated

- `output/task-4/output.txt` — two correlation tables, one for label 0 and one for label 1

---

## Task 5 — Prediction Using Degree Distribution Feature

### Description

This task builds the first classification pipeline, using the **degree distribution** of each graph as a fixed-length feature vector to distinguish Discussion from Non-Discussion threads.

### Libraries Used

| Library | Purpose |
|---|---|
| `numpy` | Build histogram feature vectors |
| `sklearn.ensemble.RandomForestClassifier` | Main classification model |
| `sklearn.model_selection.train_test_split` | Split data into train/test sets |
| `sklearn.metrics.accuracy_score` | Evaluate classification accuracy |
| `sklearn.metrics.roc_auc_score` | Evaluate AUC-ROC score |

### Custom Functions

**`degree_feature(G, bins=20)`**
- **Input:** Graph `G`, number of histogram bins (default 20)
- **Method:** Collects the degree of all nodes → uses `np.histogram(density=True)` to normalize into a probability distribution
- **Output:** A 20-dimensional numpy array representing the degree distribution of the graph
- **Purpose:** Converts each graph (of varying size) into a fixed-length 20-dimensional vector suitable for use in a classifier

**`evaluate_model(X, y, n_iterations=10, test_size=0.2)`**
- **Input:** Feature matrix `X`, label array `y`, number of iterations, test set ratio
- **Method:** Repeats 10 times with different random seeds → each iteration trains a `RandomForestClassifier(n_estimators=100)` → records accuracy and AUC
- **Output:** Dictionary `{"acc_mean": ..., "auc_mean": ...}` + prints mean ± standard deviation
- **Purpose:** Provides a more stable model evaluation by averaging over multiple train/test splits, avoiding results that depend on a single random split

### Files Generated

- `output/task-5/output.txt` — Average Accuracy and Average AUC ± std for the degree distribution feature

---

## Task 6 — Alternative Feature Representations

### Description

This task proposes and evaluates **three alternative feature representations** for the graphs, comparing classification performance against Task 5: Graph Statistics, Spectral Features, and a Hybrid combination of all three.

### Libraries Used

| Library | Purpose |
|---|---|
| `numpy` | Build feature vectors, handle padding |
| `networkx` | Compute network metrics |
| `scipy.sparse.linalg.eigsh` | Compute eigenvalues of sparse adjacency matrices |

### Custom Functions

**`graph_stat_feature(G)`**
- **Input:** Graph `G`
- **Method:** Computes 5 summary statistics: `num_nodes`, `num_edges`, `avg_degree`, `average_clustering`, `density`
- **Output:** A 5-dimensional numpy array
- **Purpose:** Summarizes the overall characteristics of a graph using simple, interpretable statistics

**`spectral_feature(G, k=10)`**
- **Input:** Graph `G`, number of eigenvalues `k` (default 10)
- **Method:** Converts graph to a sparse CSR adjacency matrix → applies `eigsh` (a stable solver for symmetric matrices) to find the `k` largest eigenvalues → sorts in descending order → pads with zeros if the graph is too small
- **Output:** A 10-dimensional numpy array of eigenvalues
- **Purpose:** Spectral features capture the global connectivity structure of the graph that simple statistics miss

**`hybrid_feature_vector(G)`**
- **Input:** Graph `G`
- **Method:** Concatenates three feature types: Degree histogram (20 dims) + Graph statistics (5 dims) + Spectral features (10 dims)
- **Output:** A 35-dimensional numpy array
- **Purpose:** Combines local (degree distribution), summary (statistics), and global (spectral) information into the richest possible graph representation

### Feature Comparison

| Feature | Dimensions | Type of Information |
|---|---|---|
| `X_stats` | 5 | Summary statistics |
| `X_spectral` | 10 | Global spectral structure |
| `X_hybrid` | 35 | Degree + statistics + spectral combined |

### Files Generated

- `output/task-6/output.txt` — accuracy and AUC results for all three feature types

---

## Task 7 — Graph Embeddings via Karate Club

### Description

This task uses the **Karate Club** library to automatically learn graph-level embeddings using deep learning and kernel-based models, replacing the manually engineered features from Tasks 5–6.

### Libraries Used

| Library | Purpose |
|---|---|
| `karateclub` | Specialized library for graph embedding and graph-level machine learning |

### Embedding Models Used

**`Graph2Vec(dimensions=128)`**
- Method: Learns embeddings in a Doc2Vec style — treats each graph as a "document" and rooted subgraphs as "words"
- Output: A 128-dimensional vector per graph
- Advantage: Learns hierarchical structural features automatically without manual feature engineering

**`FGSD()` (Family of Graph Spectral Distances)**
- Method: Uses the spectrum of the Laplacian matrix to construct a "heat kernel signature" — a spectral fingerprint of the graph
- Output: A spectral distance-based embedding vector
- Advantage: Deterministic, requires no training, and is stable across runs

**`GL2Vec()` (Graph-Level to Vector)**
- Method: An extension of Line2Vec that learns graph-level embeddings from edge structure
- Output: An embedding vector per graph
- Advantage: Combines both local and global structural information

### Pipeline

```
graphs → model.fit(graphs) → model.get_embedding() → X (matrix) → evaluate_model(X, y)
```

Each model is evaluated using `evaluate_model()` (10 iterations, RandomForest) and results are aggregated into `df_comparison`.

### Files Generated

- `output/task-7/output.txt` — comparison table of Avg Accuracy and Avg AUC for Graph2Vec, FGSD, and GL2Vec

---

## Task 8 — Summary & Comparison

### Description

This task consolidates the results from all classification approaches (Tasks 5, 6, 7), compares their performance, and provides a final conclusion on which method is most suitable for the Reddit thread classification problem.

---

## Key Functions — Quick Reference

| Function | Task | Purpose |
|---|---|---|
| `get_communities(G)` | 1 | Detect communities using Label Propagation |
| `plot_communities(G, community_dict, title)` | 1 | Draw and save graph colored by community |
| `plot_degree_distribution(G, title)` | 1 | Draw and save degree distribution histogram |
| `corr_summary(subset)` | 4 | Compute Pearson correlation for a label-filtered group of graphs |
| `degree_feature(G, bins)` | 5 | Convert a graph into a 20-dimensional degree histogram vector |
| `evaluate_model(X, y, n_iterations)` | 5–7 | Evaluate classifier over 10 train/test splits, returns mean accuracy & AUC |
| `graph_stat_feature(G)` | 6 | Produce a 5-dimensional vector of basic graph statistics |
| `spectral_feature(G, k)` | 6 | Produce a 10-dimensional vector of adjacency matrix eigenvalues |
| `hybrid_feature_vector(G)` | 6 | Produce a 35-dimensional vector combining degree + stats + spectral |
