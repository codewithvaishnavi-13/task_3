from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = Path("data/books_dataset.csv")
OUTPUT_DIR = Path("outputs")
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5,
              "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


def main():
    if not DATA_FILE.exists():
        raise SystemExit(f"Dataset not found: {DATA_FILE}. Put books_dataset.csv in the data folder.")

    df = pd.read_csv(DATA_FILE)
    required = {"title", "price_gbp", "rating"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(sorted(missing))}")

    df["price_gbp"] = pd.to_numeric(df["price_gbp"], errors="coerce")
    df["rating_numeric"] = df["rating"].astype(str).str.strip().map(RATING_MAP)
    clean = df.dropna(subset=["price_gbp"]).copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Individual chart 1: price distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(clean["price_gbp"], bins=15, kde=True, ax=ax)
    ax.set(title="Distribution of Book Prices", xlabel="Price (GBP)", ylabel="Number of Books")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_price_distribution.png", dpi=160)
    plt.close(fig)

    # Individual chart 2: number of books by rating
    counts = df["rating_numeric"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax)
    ax.set(title="Number of Books by Star Rating", xlabel="Star Rating", ylabel="Number of Books")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_books_by_rating.png", dpi=160)
    plt.close(fig)

    # Individual chart 3: average price by rating
    avg_price = df.dropna(subset=["rating_numeric", "price_gbp"]).groupby("rating_numeric")["price_gbp"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=avg_price.index.astype(int).astype(str), y=avg_price.values, ax=ax)
    ax.set(title="Average Book Price by Rating", xlabel="Star Rating", ylabel="Average Price (GBP)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_average_price_by_rating.png", dpi=160)
    plt.close(fig)

    # Individual chart 4: price spread by rating
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df.dropna(subset=["rating_numeric", "price_gbp"]),
                x="rating_numeric", y="price_gbp", ax=ax)
    ax.set(title="Price Spread Across Ratings", xlabel="Star Rating", ylabel="Price (GBP)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_price_by_rating_boxplot.png", dpi=160)
    plt.close(fig)

    # Combined dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(clean["price_gbp"], bins=15, kde=True, ax=axes[0, 0])
    axes[0, 0].set(title="Price Distribution", xlabel="Price (GBP)", ylabel="Books")

    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=axes[0, 1])
    axes[0, 1].set(title="Books by Rating", xlabel="Star Rating", ylabel="Books")

    sns.barplot(x=avg_price.index.astype(int).astype(str), y=avg_price.values, ax=axes[1, 0])
    axes[1, 0].set(title="Average Price by Rating", xlabel="Star Rating", ylabel="Average Price (GBP)")

    sns.boxplot(data=df.dropna(subset=["rating_numeric", "price_gbp"]),
                x="rating_numeric", y="price_gbp", ax=axes[1, 1])
    axes[1, 1].set(title="Price Spread by Rating", xlabel="Star Rating", ylabel="Price (GBP)")

    fig.suptitle("Books Dataset — Exploratory Visualization Dashboard", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    dashboard_path = OUTPUT_DIR / "books_dashboard.png"
    fig.savefig(dashboard_path, dpi=180)
    plt.close(fig)

    print(f"Charts saved in: {OUTPUT_DIR.resolve()}")
    print(f"Dashboard: {dashboard_path.resolve()}")


if __name__ == "__main__":
    main()
