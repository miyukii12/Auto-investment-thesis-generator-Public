# Goodreads Book Data Analysis

This dataset offers a glimpse into the vast world of books on Goodreads, detailing their ratings, counts, and publication information.

## The Data

The dataset comprises **10,000 books** with **23 distinct columns**. Notably, there are some missing values, with `language_code` having the highest count of **1084 missing entries**, followed by `original_title` and `isbn13`.

## What We Did

We embarked on an analytical journey to understand the Goodreads book data. Our approach included:

*   **Correlation Analysis:** We examined how different rating metrics and book identifiers relate to each other.
*   **Outlier Detection:** We identified books with unusually high or low values across key numerical features.
*   **Clustering:** We grouped books based on their characteristics to uncover distinct patterns.
*   **Category Breakdown:** We analyzed the most frequent authors, titles, and languages present in the dataset.

## What We Found

Our exploration yielded several interesting insights:

*   **Strong Rating Interdependence:** There's a **remarkably strong positive correlation** between various rating counts (e.g., `ratings_count` and `work_ratings_count` show an r-value of 0.995). This suggests that books with more overall ratings tend to have proportionally more ratings across all star categories.
*   **Prevalence of Outliers:** The data is characterized by a **significant number of outliers**, especially in rating-related columns like `ratings_count` and `work_ratings_count`. This indicates that a small number of books have exceptionally high engagement.
    ![distribution_outliers](distribution_outliers.png)
*   **Distinct Book Clusters:** We identified **three distinct clusters of books**. One cluster stands out with exceptionally high `isbn13` values, suggesting a potential data anomaly or a specific characteristic of those entries.
    ![clusters](clusters.png)
*   **Authorial Dominance:** A few authors dominate the top entries in the dataset. **Stephen King** leads with 60 books, followed closely by **Nora Roberts** (59) and **Dean Koontz** (47).

![correlation_heatmap](correlation_heatmap.png)

## What To Do With This

These findings have practical implications:

*   **Understand Rating Dynamics:** The high correlation in rating counts implies that overall popularity is a strong indicator across all rating levels. This can be used to quickly identify highly-rated books.
*   **Address Data Quality:** The presence of outliers and missing values, particularly in `language_code`, warrants further investigation and potential data cleaning to ensure robust analysis.
*   **Explore Cluster Characteristics:** Further analysis into the book characteristics within each cluster could reveal unique market segments or reader preferences.
*   **Leverage Author Popularity:** The dominance of certain authors can be a starting point for genre analysis or for identifying trends in popular fiction.