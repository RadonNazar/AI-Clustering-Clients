# Client Segmentation Clustering Homework

This project completes four clustering tasks for the ClientScope business context.

## Completed tasks

1. Creates a dataset with `sklearn.datasets.make_blobs`.
2. Uses the required parameters:
   - `n_samples=600`
   - `centers=5`
   - `cluster_std=1.2`
   - `random_state=0`
3. Converts the data to `pandas.DataFrame`.
4. Names features `income` and `spending_score`.
5. Visualizes the raw points on a scatter plot.
6. Applies `KMeans(n_clusters=5, random_state=0)`.
7. Adds a `segment` column to the DataFrame.
8. Applies `DBSCAN(eps=1.5, min_samples=10)`.
9. Adds a `cluster_dbscan` column to the DataFrame.
10. Saves a side-by-side comparison chart as `client_segmentation_comparison.png`.

## How to run

```bash
cd /Users/radonnazar/Documents/AI-Clustering-Clients
source .venv/bin/activate
python client_clustering_homework.py
```

## Output files

- `client_transactions.csv`
- `client_raw_scatter.png`
- `client_kmeans_segmentation.png`
- `client_dbscan_segmentation.png`
- `client_segmentation_comparison.png`
