# Recommendation System

Collaborative filtering and matrix factorization recommendation engine built with Python, pandas, NumPy, scikit-learn, and Matplotlib.

## Project Structure

- `recommender_system.py`: Core recommendation engine (User-Based, Item-Based, TruncatedSVD, and categorized hybrid ranking) plus chart/JSON export.
- `data/interactions.csv`: User interaction dataset (`user_id`, `item_id`, `category`, `rating`, `purchases`, `searches`).
- `assets/recommendations_overview.png`: Generated chart of top ranked recommendations per active user.
- `recommendations_output.json`: Exported categorized recommendations output.
- `requirements.txt`: Python dependencies.

## Setup and Run

```bash
pip install -r requirements.txt
python recommender_system.py