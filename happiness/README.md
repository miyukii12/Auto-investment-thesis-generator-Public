# Understanding Global Well-being: An Analysis of the Happiness Dataset

This dataset offers a comprehensive look into the factors influencing global happiness and well-being across various countries and years.

## The Data

The `happiness.csv` dataset comprises **2,363 records** and **11 distinct columns**, offering insights into societal and individual well-being. Key variables include "Life Ladder" (a measure of happiness), "Log GDP per capita," "Social support," "Healthy life expectancy at birth," "Freedom to make life choices," "Generosity," and "Perceptions of corruption."

Notable missingness exists in several columns, with "Perceptions of corruption" having the most missing values (**125**), followed by "Generosity" (**81**) and "Healthy life expectancy at birth" (**63**).

## What We Did

Our analysis focused on understanding the relationships between various factors and the "Life Ladder" score, as well as identifying distinct groups within the data. We performed the following analyses:

*   **Correlation Analysis:** We examined the strength and direction of linear relationships between different variables, visualized in a heatmap.
*   **Outlier Detection:** We identified data points that significantly deviate from the rest of the data for each numerical variable.
*   **Clustering:** We used K-Means clustering to group countries based on several key characteristics, aiming to uncover distinct patterns in well-being.
*   **Category and Time Series Analysis:** We explored country-specific data and temporal trends where applicable.

![correlation_heatmap](correlation_heatmap.png)

## What We Found

Our investigation yielded several key insights into global well-being:

*   **Strong Economic and Health Links to Happiness:** There is a **very strong positive correlation between "Life Ladder" and "Log GDP per capita" (r=0.784)**, and also between "Life Ladder" and "Healthy life expectancy at birth" (r=0.715). This suggests that economic prosperity and good health are significant drivers of happiness.
*   **Social Fabric Matters:** **"Social support" shows a substantial positive correlation with "Life Ladder" (r=0.723)**, highlighting the importance of strong social connections for individual well-being.
*   **Freedom and Corruption Interplay:** **"Freedom to make life choices" is negatively correlated with "Perceptions of corruption" (r=-0.466)**, indicating that greater freedom is associated with lower perceived corruption.
*   **Distinct Well-being Clusters Emerge:** Our clustering analysis revealed **three distinct groups of countries**. Cluster 2, for instance, is characterized by the **highest "Life Ladder" scores (mean 7.065)**, along with the highest "Log GDP per capita" and "Healthy life expectancy at birth," and notably lower "Perceptions of corruption."

![distribution_outliers](distribution_outliers.png)
![clusters](clusters.png)

## What To Do With This

These findings have several implications:

*   **Policy Focus:** Governments and international organizations can prioritize policies that foster economic growth, improve public health, and strengthen social safety nets to enhance overall life satisfaction.
*   **Addressing Corruption:** Efforts to combat corruption are likely to have a positive ripple effect on individual freedom and potentially well-being.
*   **Further Investigation:** The identified outliers in "Social support" and "Generosity" warrant further investigation to understand if they represent genuine extreme cases or potential data quality issues. The distinct clusters suggest that tailored approaches to improving well-being may be more effective than one-size-fits-all solutions.