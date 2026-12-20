"""Product Recommendation Engine using TF-IDF + cosine similarity.

Built from scratch (no scikit-learn) to demonstrate core IR/ML concepts:
tokenisation, TF-IDF weighting, and cosine similarity for content-based
recommendation -- the same family of techniques used in e-commerce
search and recommendation systems.

Usage:
    python recommender.py "wireless headphones for gym"
    python recommender.py --similar "Running Shoes Pro"
"""
import argparse
import csv
import math
import os
import re
from collections import Counter, defaultdict

STOPWORDS = {"a", "an", "the", "for", "and", "or", "of", "to", "in", "with", "on", "is"}


def tokenise(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class TfidfRecommender:
    def __init__(self, documents):
        self.documents = documents
        self.doc_tokens = [tokenise(d) for d in documents]
        self.vocab = sorted({t for toks in self.doc_tokens for t in toks})
        self.index = {t: i for i, t in enumerate(self.vocab)}
        n = len(documents)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in self.vocab}
        self.vectors = [self._vectorise(toks) for toks in self.doc_tokens]

    def _vectorise(self, tokens):
        tf = Counter(tokens)
        vec = defaultdict(float)
        for term, count in tf.items():
            if term in self.idf:
                vec[term] = (1 + math.log(count)) * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(t, 0.0) for t, v in a.items())

    def recommend(self, query, top_k=5, exclude_index=None):
        qvec = self._vectorise(tokenise(query))
        scored = [
            (self._cosine(qvec, vec), i)
            for i, vec in enumerate(self.vectors)
            if i != exclude_index
        ]
        scored.sort(reverse=True)
        return [(score, i) for score, i in scored[:top_k] if score > 0]


def load_catalog(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="TF-IDF product recommender")
    parser.add_argument("query", nargs="?", default="wireless headphones for gym")
    parser.add_argument("--similar", help="Recommend products similar to this product name")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    catalog = load_catalog(os.path.join(here, "data", "products.csv"))
    docs = [f"{p['name']} {p['category']} {p['description']} {p['tags']}" for p in catalog]
    engine = TfidfRecommender(docs)

    if args.similar:
        match = next((i for i, p in enumerate(catalog)
                      if p["name"].lower() == args.similar.lower()), None)
        if match is None:
            print(f"Product not found: {args.similar}")
            print("Available:", ", ".join(p["name"] for p in catalog))
            return
        print(f"Products similar to: {catalog[match]['name']}\n")
        results = engine.recommend(docs[match], args.top_k, exclude_index=match)
    else:
        print(f"Recommendations for query: {args.query!r}\n")
        results = engine.recommend(args.query, args.top_k)

    for rank, (score, i) in enumerate(results, 1):
        p = catalog[i]
        print(f"{rank}. {p['name']} ({p['category']}) - Rs.{p['price_inr']} "
              f"[similarity {score:.3f}]")
        print(f"   {p['description']}")


if __name__ == "__main__":
    main()
