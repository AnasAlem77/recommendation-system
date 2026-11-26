import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class RecommendationEngine:
    def __init__(self, interactions: pd.DataFrame):
        required_cols = {"user_id", "item_id", "category", "rating", "purchases", "searches"}
        missing = required_cols - set(interactions.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        self.df = interactions.copy()
        self.item_categories = (
            self.df.groupby("item_id")["category"].first().to_dict()
        )

        # Combine explicit ratings with behavioral engagement signals
        self.df["engagement_score"] = (
            self.df["rating"].astype(float)
            + 0.5 * self.df["purchases"].astype(float)
            + 0.2 * self.df["searches"].astype(float)
        )

        self.user_item_matrix = self.df.pivot_table(
            index="user_id",
            columns="item_id",
            values="engagement_score",
            aggfunc="max",
            fill_value=0.0,
        )

    def recommend_user_based(self, user_id: str, top_n: int = 5) -> pd.Series:
        if user_id not in self.user_item_matrix.index:
            return self._popular_unseen_fallback(user_id, top_n)

        sim_matrix = cosine_similarity(self.user_item_matrix)
        sim_df = pd.DataFrame(
            sim_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )

        user_sims = sim_df.loc[user_id].drop(index=user_id)
        seen_items = self.user_item_matrix.loc[user_id]
        unseen_items = seen_items[seen_items == 0].index

        if len(unseen_items) == 0:
            return pd.Series(dtype=float)

        scores = {}
        weights_sum = np.abs(user_sims).sum()
        for item in unseen_items:
            neighbor_scores = self.user_item_matrix.loc[user_sims.index, item]
            if weights_sum > 0:
                scores[item] = float(np.dot(user_sims, neighbor_scores) / weights_sum)
            else:
                scores[item] = float(neighbor_scores.mean())

        return pd.Series(scores, dtype=float).sort_values(ascending=False).head(top_n)

    def recommend_item_based(self, user_id: str, top_n: int = 5) -> pd.Series:
        if user_id not in self.user_item_matrix.index:
            return self._popular_unseen_fallback(user_id, top_n)

        item_sim = cosine_similarity(self.user_item_matrix.T)
        sim_df = pd.DataFrame(
            item_sim,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns,
        )

        user_profile = self.user_item_matrix.loc[user_id]
        rated_items = user_profile[user_profile > 0].index
        unseen_items = user_profile[user_profile == 0].index

        if len(unseen_items) == 0:
            return pd.Series(dtype=float)

        if len(rated_items) == 0:
            return self._popular_unseen_fallback(user_id, top_n)

        scores = {}
        for item in unseen_items:
            sims = sim_df.loc[item, rated_items]
            denom = np.abs(sims).sum()
            if denom > 0:
                scores[item] = float(np.dot(sims, user_profile[rated_items]) / denom)
            else:
                scores[item] = 0.0

        return pd.Series(scores, dtype=float).sort_values(ascending=False).head(top_n)

    def recommend_matrix_factorization(
        self, user_id: str, top_n: int = 5, n_components: int = 2
    ) -> pd.Series:
        if user_id not in self.user_item_matrix.index:
            return self._popular_unseen_fallback(user_id, top_n)

        n_users, n_items = self.user_item_matrix.shape
        max_k = min(n_users, n_items) - 1
        if max_k < 1:
            return self.recommend_item_based(user_id, top_n=top_n)

        k = min(n_components, max_k)
        svd = TruncatedSVD(n_components=k, random_state=42)
        user_factors = svd.fit_transform(self.user_item_matrix.values)
        reconstructed = np.dot(user_factors, svd.components_)

        pred_df = pd.DataFrame(
            reconstructed,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns,
        )

        user_profile = self.user_item_matrix.loc[user_id]
        unseen_items = user_profile[user_profile == 0].index
        if len(unseen_items) == 0:
            return pd.Series(dtype=float)

        scores = pred_df.loc[user_id, unseen_items]
        return scores.sort_values(ascending=False).head(top_n)

    def _popular_unseen_fallback(self, user_id: str, top_n: int) -> pd.Series:
        popularity = self.user_item_matrix.mean(axis=0)
        if user_id in self.user_item_matrix.index:
            seen = self.user_item_matrix.loc[user_id]
            popularity = popularity[seen == 0]
        return popularity.sort_values(ascending=False).head(top_n)

    def build_ranked_categorized_recommendations(
        self, user_id: str, top_n_per_category: int = 2
    ) -> dict[str, list[dict]]:
        all_items_count = len(self.user_item_matrix.columns)
        ub = self.recommend_user_based(user_id, top_n=all_items_count)
        ib = self.recommend_item_based(user_id, top_n=all_items_count)
        mf = self.recommend_matrix_factorization(user_id, top_n=all_items_count)

        def normalize(s: pd.Series) -> pd.Series:
            if s.empty or s.max() == s.min():
                return s * 0.0
            return (s - s.min()) / (s.max() - s.min())

        combined = (
            0.35 * normalize(ub)
            + 0.40 * normalize(ib)
            + 0.25 * normalize(mf)
        ).sort_values(ascending=False)

        categorized: dict[str, list[dict]] = {}
        for item_id, score in combined.items():
            cat = self.item_categories.get(item_id, "General")
            categorized.setdefault(cat, [])
            if len(categorized[cat]) < top_n_per_category:
                categorized[cat].append({
                    "rank": len(categorized[cat]) + 1,
                    "item_id": item_id,
                    "hybrid_score": round(float(score), 4),
                })

        return categorized


def save_chart(grouped_by_user: dict[str, dict[str, list[dict]]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(grouped_by_user), figsize=(12, 4.5), dpi=150)
    if len(grouped_by_user) == 1:
        axes = [axes]

    for ax, (user_id, categories) in zip(axes, grouped_by_user.items()):
        labels = []
        scores = []
        for cat, entries in categories.items():
            for entry in entries:
                labels.append(f"{entry['item_id']} [{cat}]")
                scores.append(entry["hybrid_score"])

        labels = labels[::-1]
        scores = scores[::-1]
        ax.barh(labels, scores)
        ax.set_xlim(0, 1.1)
        ax.set_xlabel("Normalized Hybrid Score")
        ax.set_title(f"Top Recommendations: {user_id}")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def run_pipeline(csv_path: Path, active_users: list[str]) -> None:
    df = pd.read_csv(csv_path)
    engine = RecommendationEngine(df)

    results: dict[str, dict[str, list[dict]]] = {}
    for user in active_users:
        grouped = engine.build_ranked_categorized_recommendations(user, top_n_per_category=2)
        results[user] = grouped
        print(f"\n=== Ranked & Categorized Recommendations for {user} ===")
        for category, items in grouped.items():
            print(f"[{category}]")
            for item in items:
                print(
                    f"  #{item['rank']} {item['item_id']} "
                    f"(hybrid_score={item['hybrid_score']})"
                )

    Path("recommendations_output.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    save_chart(results, Path("assets/recommendations_overview.png"))


if __name__ == "__main__":
    run_pipeline(
        csv_path=Path("data/interactions.csv"),
        active_users=["active_u1", "active_u2"],
    )