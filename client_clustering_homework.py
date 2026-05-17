from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs


BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "client_transactions.csv"
RAW_SCATTER_PATH = BASE_DIR / "client_raw_scatter.png"
KMEANS_PATH = BASE_DIR / "client_kmeans_segmentation.png"
DBSCAN_PATH = BASE_DIR / "client_dbscan_segmentation.png"
COMPARISON_PATH = BASE_DIR / "client_segmentation_comparison.png"


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def create_client_dataset() -> pd.DataFrame:
    x, true_labels = make_blobs(
        n_samples=600,
        centers=5,
        cluster_std=1.2,
        random_state=0,
    )

    df = pd.DataFrame(x, columns=["income", "spending_score"])
    df["true_group"] = true_labels
    return df


def save_raw_scatter(df: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 7))
    plt.scatter(
        df["income"],
        df["spending_score"],
        color="#2f80ed",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.4,
    )
    plt.title("Client Transactions Raw Data")
    plt.xlabel("Income")
    plt.ylabel("Spending Score")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RAW_SCATTER_PATH, dpi=160)
    plt.close()


def apply_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    model = KMeans(n_clusters=5, random_state=0, n_init=10)
    df = df.copy()
    df["segment"] = model.fit_predict(df[["income", "spending_score"]])
    return df


def apply_dbscan(df: pd.DataFrame) -> pd.DataFrame:
    model = DBSCAN(eps=1.5, min_samples=10)
    df = df.copy()
    df["cluster_dbscan"] = model.fit_predict(df[["income", "spending_score"]])
    return df


def save_cluster_scatter(
    df: pd.DataFrame,
    label_column: str,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        df["income"],
        df["spending_score"],
        c=df[label_column],
        cmap="tab10",
        alpha=0.82,
        edgecolor="white",
        linewidth=0.35,
    )
    plt.title(title)
    plt.xlabel("Income")
    plt.ylabel("Spending Score")
    plt.grid(alpha=0.25)
    plt.colorbar(scatter, label=label_column)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_comparison_chart(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    kmeans_plot = axes[0].scatter(
        df["income"],
        df["spending_score"],
        c=df["segment"],
        cmap="tab10",
        alpha=0.82,
        edgecolor="white",
        linewidth=0.35,
    )
    axes[0].set_title("K-Means Segmentation")
    axes[0].set_xlabel("Income")
    axes[0].set_ylabel("Spending Score")
    axes[0].grid(alpha=0.25)
    fig.colorbar(kmeans_plot, ax=axes[0], label="segment")

    dbscan_plot = axes[1].scatter(
        df["income"],
        df["spending_score"],
        c=df["cluster_dbscan"],
        cmap="tab10",
        alpha=0.82,
        edgecolor="white",
        linewidth=0.35,
    )
    axes[1].set_title("DBSCAN Segmentation")
    axes[1].set_xlabel("Income")
    axes[1].set_ylabel("Spending Score")
    axes[1].grid(alpha=0.25)
    fig.colorbar(dbscan_plot, ax=axes[1], label="cluster_dbscan")

    fig.suptitle("Client Segmentation Comparison", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=160)
    plt.close()


def print_cluster_summary(df: pd.DataFrame, label_column: str) -> None:
    summary = (
        df[label_column]
        .value_counts()
        .sort_index()
        .rename_axis(label_column)
        .reset_index(name="client_count")
    )
    print(summary.to_string(index=False))


def main() -> None:
    print_section("Task 1. Data preparation")
    df = create_client_dataset()
    save_raw_scatter(df)
    print("Client dataset was created with make_blobs.")
    print(f"DataFrame shape: {df.shape}")
    print(df.head().to_string(index=False))
    print(f"\nRaw scatter plot saved to: {RAW_SCATTER_PATH.name}")

    print_section("Task 2. K-Means clustering")
    df = apply_kmeans(df)
    save_cluster_scatter(
        df,
        label_column="segment",
        title="K-Means Client Segmentation",
        output_path=KMEANS_PATH,
    )
    print("K-Means model trained with n_clusters=5 and random_state=0.")
    print("K-Means segment counts:")
    print_cluster_summary(df, "segment")
    print(f"\nK-Means plot saved to: {KMEANS_PATH.name}")

    print_section("Task 3. DBSCAN clustering")
    df = apply_dbscan(df)
    save_cluster_scatter(
        df,
        label_column="cluster_dbscan",
        title="DBSCAN Client Segmentation",
        output_path=DBSCAN_PATH,
    )
    print("DBSCAN model trained with eps=1.5 and min_samples=10.")
    print("DBSCAN cluster counts:")
    print_cluster_summary(df, "cluster_dbscan")
    print(f"\nDBSCAN plot saved to: {DBSCAN_PATH.name}")

    print_section("Task 4. Algorithm comparison")
    save_comparison_chart(df)
    df.to_csv(DATA_CSV, index=False)
    print(f"Comparison chart saved to: {COMPARISON_PATH.name}")
    print(f"Final DataFrame saved to: {DATA_CSV.name}")
    print("\nConclusion:")
    print(
        "K-Means is effective here because the generated data has five compact groups. "
        "DBSCAN can find dense regions and noise, but with this dataset and eps=1.5 it may "
        "merge nearby dense regions differently. The side-by-side chart makes this behavior visible."
    )


if __name__ == "__main__":
    main()
