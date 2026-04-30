# Amazon Furniture Market Review Analysis

An end-to-end NLP and market intelligence pipeline that analyzes **88,631 Amazon US furniture reviews (2008–2015)** using LLM-powered structured extraction, embedding-based clustering, and temporal trend analysis to surface actionable insights about the Amazon furniture market.

---

## Project Overview

This project answers a core business question: **What does the Amazon furniture market look like through the lens of customer reviews? And is it worth entering the furniture market?** It goes beyond simple sentiment scoring by using a large language model to extract structured, comparable signals from every review — pain points, positives, themes, and purchase decision factors — then aggregates and analyzes them at scale.

---

## Pipeline Architecture

The notebook is organized into 9 sequential parts:

| Part | Description                                       |
| ---- | ------------------------------------------------- |
| 1    | Setup and Data Loading                            |
| 2    | LLM and Embedding Model Initialization            |
| 3    | Exploratory Data Analysis (EDA)                   |
| 4    | Structured LLM Extraction (Parallel)              |
| 5    | Aggregate Analysis of Extracted Insights          |
| 6    | Embedding-Based Clustering (PCA + t-SNE + KMeans) |
| 7    | Temporal Trend Analysis (2008–2015)               |
| 8    | Top vs Bottom Product Comparison                  |
| 9    | Executive Summary                                 |

---

## Dataset

- **Source:** Amazon US Furniture Reviews (`amazon_reviews_us_Furniture_v1_00`)
- **Original size:** 89,464 reviews across 32,842 unique products
- **After cleaning:** 88,631 reviews (99.13% retention)
- **Date range:** January 2008 – August 2015
- **Columns:** marketplace, customer_id, review_id, product_id, product_title, star_rating, helpful_votes, verified_purchase, review_headline, review_body, review_date

### Data Cleaning Steps

1. Dropped 11 rows with null `product_title` or `review_body`
2. Filled 1 null `review_headline` with empty string
3. Removed HTML tags from 9,841 reviews
4. Dropped 44 noise reviews under 3 characters
5. Removed 778 reviews from 344 miscategorized non-furniture products (clocks, heaters, clothing, etc).

---

## Tech Stack

| Component                | Tool                                           |
| ------------------------ | ---------------------------------------------- |
| LLM                      | `google/gemini-2.5-flash-lite` via OpenRouter  |
| Embeddings               | `openai/text-embedding-3-small` via OpenRouter |
| Async processing         | `aiohttp` (20 concurrent requests)             |
| Dimensionality reduction | PCA (1536→50) + t-SNE (50→2D)                  |
| Clustering               | KMeans (k=10)                                  |
| Visualization            | Plotly (interactive) + kaleido (PNG export)    |
| Data                     | pandas, numpy                                  |

---

## LLM Extraction (Part 4)

Each of the 88,631 reviews was sent to Gemini 2.5 Flash Lite with a structured prompt that extracts:

```json
{
  "pain_points": ["2-3 word problems"],
  "positive_aspects": ["2-3 word positives"],
  "main_themes": ["2-3 word topics"],
  "sentiment": "positive | negative | mixed | neutral",
  "purchase_decision_factors": ["2-3 word factors"]
}
```

- **Processed:** 86,158 reviews successfully
- **Success rate:** 97.2%
- **Processing time:** ~274 minutes at 20 concurrent requests
- **Output:** `furniture_review_insights.json` (71.72 MB)

**Sentiment distribution across all processed reviews:**
| Sentiment | Count | % |
|-----------|-------|---|
| Positive | 55,379 | 64.3% |
| Mixed | 15,968 | 18.5% |
| Negative | 14,498 | 16.8% |
| Neutral | 313 | 0.4% |

---

## Key Findings

### Finding 1 — Assembly Is the #1 Market Factor

- **Difficult assembly** is the single most common pain point: **2,312 mentions**
- **Easy assembly** is the single most celebrated positive: **13,954 mentions**
- Assembly experience dominates both sides of the review spectrum — it is the primary differentiator between winners and losers in the furniture market.

### Finding 2 — What Drives 1–2 Star Ratings

The top pain points in low-rated reviews:

1. Poor quality — 798 mentions (5.6% of low-rated reviews)
2. Difficult assembly — 660 mentions (4.6%)
3. Cheap material — 621 mentions (4.3%)
4. Missing parts — 435 mentions (3.0%)
5. Poor durability — 419 mentions (2.9%)

Six of the top 15 low-rated pain points relate to **material and build quality** — product quality failure is the primary driver of negative reviews, not just assembly difficulty.

### Finding 3 — Even Satisfied Customers Mention Issues

4–5 star reviews still contain **44,794 pain point mentions** (avg. 0.7 per review). The most common issues among happy customers:

- Difficult assembly: 1,147 mentions
- Assembly time: 433 mentions
- Unclear instructions: 326 mentions

This confirms assembly difficulty is a **universal furniture challenge**, not just a signal of low-quality products.

### Finding 4 — The Formula for 5-Star Furniture

Top positives driving high ratings:

1. Easy assembly — 12,691 mentions (19.9% of high-rated reviews)
2. Sturdy build — 5,933 mentions (9.3%)
3. Looks great — 2,668 mentions (4.2%)
4. Good quality — 2,589 mentions (4.1%)
5. Attractive design — 2,254 mentions (3.5%)
6. Great value — 2,058 mentions (3.2%)

Nearly **1 in 5** satisfied customers specifically celebrate easy assembly.

### Finding 5 — Top 6 Market Themes (by mention volume)

1. Product quality — 15,051 mentions
2. Assembly quality — 12,993 mentions
3. Value for money — 12,382 mentions
4. Durability — 9,050 mentions
5. Material quality — 7,124 mentions
6. Product appearance — 6,881 mentions

---

## Embedding Clustering (Part 6)

86,158 review texts were embedded using `text-embedding-3-small` (1,536-dimensional vectors, ~1 GB), then reduced via:

- **PCA:** 1,536 → 50 dimensions (48.7% variance retained)
- **t-SNE:** 50 → 2D (KL divergence 2.43 — excellent fit)

**KMeans with k=10** was chosen over the silhouette-optimal k=15 to preserve business-interpretable cluster granularity:

| Cluster | Segment                      | Size   | Avg Rating |
| ------- | ---------------------------- | ------ | ---------- |
| 0       | Seating Comfort Buyers       | 7,473  | 3.85★      |
| 1       | Complex Assembly Furniture   | 7,214  | 4.00★      |
| 2       | Assembly-Intensive Products  | 4,727  | 4.01★      |
| 3       | Soft Furnishings & Textiles  | 7,464  | 4.15★      |
| 4       | Decorative & Visual Appeal   | 13,392 | 4.03★      |
| 5       | Compact & Small Furniture    | 7,614  | 3.99★      |
| 6       | Standard Flat-Pack Furniture | 9,911  | 3.98★      |
| 7       | Mattress & Foam Products     | 5,673  | 4.24★      |
| 8       | Core Flat-Pack Assembly      | 16,874 | 3.90★      |
| 9       | Table & Chair Structural     | 5,816  | 4.12★      |

---

## Temporal Trend Analysis (Part 7)

Review volume and satisfaction improved consistently from 2008 to 2015:

| Year | Reviews | Avg Rating | % Positive | % Negative |
| ---- | ------- | ---------- | ---------- | ---------- |
| 2008 | 3,933   | 3.84       | 60.2%      | 20.7%      |
| 2009 | 6,677   | 3.88       | 60.5%      | 19.6%      |
| 2010 | 11,288  | 3.93       | 61.2%      | 18.0%      |
| 2011 | 11,028  | 3.93       | 61.6%      | 18.1%      |
| 2012 | 12,327  | 3.98       | 63.4%      | 17.1%      |
| 2013 | 13,089  | 4.03       | 64.0%      | 16.0%      |
| 2014 | 13,656  | 4.09       | 67.6%      | 15.3%      |
| 2015 | 14,160  | 4.15       | 69.5%      | 14.5%      |

- **Market growth:** 260% review volume increase over 7 years
- **Quality improvement:** +0.31 stars average rating
- **Sentiment shift:** +9.3pp positive, −6.2pp negative
- **Pain points declining:** Difficult assembly fell from 25.2 → 22.0 per 1,000 reviews; missing parts fell from 10.2 → 6.2

---
