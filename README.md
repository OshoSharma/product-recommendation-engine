# Product Recommendation Engine (TF-IDF + Cosine Similarity)

Content-based recommender built from scratch in pure Python: tokenisation,
TF-IDF weighting, cosine similarity. Supports free-text search queries and
"more like this" product-to-product recommendations over a sample catalog.

## Run
```bash
python recommender.py "wireless headphones for gym"
python recommender.py --similar "Running Shoes Pro"
```
No external dependencies.

## Concepts demonstrated
- Information retrieval: TF-IDF, inverted vocabulary, cosine similarity
- Recommendation systems: content-based filtering
- Clean CLI design with argparse

## Interview talking points
- Why TF-IDF over raw counts (rare terms carry more signal)
- Cold-start problem and how content-based filtering helps new products
- How this scales: sparse matrices, approximate nearest neighbours, embeddings
