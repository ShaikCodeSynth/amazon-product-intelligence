# Amazon Sales Dataset - Analysis Summary

Generated 2026-11-29 16:40 from 1,348 clean products.

## Key findings

- **Overview:** The clean dataset has 1,348 products in 9 main categories.
- **Pricing & discounts:** 49% of products are discounted by half or more; the median discount is 49%.
- **Ratings:** Ratings are high overall: 75% of products have 4.0 stars or more, only 3% are below 3.5.
- **Categories:** Three categories make up 97% of all products: Electronics, Home & Kitchen, Computers & Accessories.
- **Popularity:** Popularity is concentrated: the top 10% of products hold 61% of all ratings, the top 1% alone 19%.
- **Reviews & users:** The 10,588 review rows contain 9,255 unique reviews; 759 reviews are shown on more than one product (related listings).
- **Correlations:** Apart from the two prices, the strongest relation is discounted_price vs discount_percentage (-0.36, weak).

## Overview

- The clean dataset has 1,348 products in 9 main categories.
- The typical (median) product costs ₹899; the average is ₹3,310, pulled up by a few expensive products.
- Products are discounted by 49% (median) and rated 4.09 out of 5 on average.

**Overview kpis**

| metric | value |
| --- | --- |
| Products | 1,348.00 |
| Main categories | 9.00 |
| Sub categories | 29.00 |
| Median price | 899.00 |
| Average price | 3,310.12 |
| Median discount % | 49.00 |
| Average rating | 4.09 |
| Total ratings | 23,801,471.00 |
| Reviews in data | 10,588.00 |
| Unique reviewers | 9,036.00 |

## Pricing & discounts

- 49% of products are discounted by half or more; the median discount is 49%.
- Most products (30%) cost ₹1,000-4,999 after discount.
- The Under ₹200 band has the highest average discount (56%).

![02_discount_distribution](figures/02_discount_distribution.png)

![02_discount_by_price_band](figures/02_discount_by_price_band.png)

**Price bands**

| price_band | products | avg_discount_pct | avg_rating | share_pct |
| --- | --- | --- | --- | --- |
| Under ₹200 | 158 | 55.97 | 4.04 | 11.72 |
| ₹200-499 | 341 | 54.32 | 4.08 | 25.30 |
| ₹500-999 | 237 | 46.04 | 4.11 | 17.58 |
| ₹1,000-4,999 | 409 | 43.62 | 4.07 | 30.34 |
| ₹5,000+ | 203 | 33.41 | 4.17 | 15.06 |

## Ratings

- Ratings are high overall: 75% of products have 4.0 stars or more, only 3% are below 3.5.
- Average rating differs by just 0.17 stars between discount bands, so discount size says little about rating.

![03_rating_distribution](figures/03_rating_distribution.png)

![03_rating_by_discount_band](figures/03_rating_by_discount_band.png)

**Rating distribution**

| rating | products |
| --- | --- |
| 2.00 | 1 |
| 2.30 | 1 |
| 2.60 | 1 |
| 2.80 | 2 |
| 2.90 | 1 |
| 3.00 | 3 |
| 3.10 | 4 |
| 3.20 | 2 |
| 3.30 | 15 |
| 3.40 | 10 |

## Categories

- Three categories make up 97% of all products: Electronics, Home & Kitchen, Computers & Accessories.
- Among categories with 10+ products, Computers & Accessories has the deepest discounts (53% on average) and Office Products the smallest (12%).
- Office Products is rated highest (4.31); 5 small categories (7 products) are too small to compare.

![04_products_per_category](figures/04_products_per_category.png)

![04_discount_per_category](figures/04_discount_per_category.png)

**Main categories**

| main_category | products | median_price | avg_discount_pct | avg_rating | total_ratings | share_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Electronics | 490 | 1,384.00 | 49.91 | 4.08 | 14208441 | 36.35 |
| Home & Kitchen | 447 | 1,199.00 | 40.17 | 4.04 | 2990077 | 33.16 |
| Computers & Accessories | 373 | 399.00 | 53.09 | 4.15 | 6335182 | 27.67 |
| Office Products | 31 | 178.00 | 12.35 | 4.31 | 149675 | 2.30 |
| Musical Instruments | 2 | 638.00 | 46.00 | 3.90 | 88882 | 0.15 |
| Home Improvement | 2 | 337.00 | 57.50 | 4.25 | 8566 | 0.15 |
| Car & Motorbike | 1 | 2,339.00 | 42.00 | 3.80 | 1118 | 0.07 |
| Health & Personal Care | 1 | 899.00 | 53.00 | 4.00 | 3663 | 0.07 |
| Toys & Games | 1 | 150.00 | 0.00 | 4.30 | 15867 | 0.07 |

## Popularity

- Popularity is concentrated: the top 10% of products hold 61% of all ratings, the top 1% alone 19%.
- The most-rated product is "AmazonBasics Flexible Premium HDMI Cable (Bl…" with 426,973 ratings; the median product has 4,740.
- 9 of the top 10 are colour/size variants that share one rating count, so the same ratings are counted on several listings.

![05_top_rated_products](figures/05_top_rated_products.png)

**Top rated products**

| product_id | product_name | main_category | discounted_price | rating | rating_count |
| --- | --- | --- | --- | --- | --- |
| B07KSMBL2H | AmazonBasics Flexible Premium HDMI Cable (Bl… | Electronics | 219.00 | 4.40 | 426973 |
| B014I8SSD0 | Amazon Basics High-Speed HDMI Cable, 6 Feet… | Electronics | 309.00 | 4.40 | 426973 |
| B014I8SX4Y | Amazon Basics High-Speed HDMI Cable, 6 Feet… | Electronics | 309.00 | 4.40 | 426973 |
| B07GPXXNNG | boAt Bassheads 100 in Ear Wired Earphones wi… | Electronics | 349.00 | 4.10 | 363713 |
| B07GQD4K6L | boAt Bassheads 100 in Ear Wired Earphones wi… | Electronics | 379.00 | 4.10 | 363713 |
| B071Z8M4KX | boAt BassHeads 100 in-Ear Wired Headphones w… | Electronics | 365.00 | 4.10 | 363711 |
| B09GFPVD9Y | Redmi 9 Activ (Carbon Black, 4GB RAM, 64GB S… | Electronics | 8,499.00 | 4.10 | 313836 |
| B09GFLXVH9 | Redmi 9A Sport (Coral Green, 2GB RAM, 32GB S… | Electronics | 6,499.00 | 4.10 | 313836 |
| B09GFM8CGS | Redmi 9A Sport (Carbon Black, 2GB RAM, 32GB… | Electronics | 6,499.00 | 4.10 | 313832 |
| B09GFPN6TP | Redmi 9A Sport (Coral Green, 3GB RAM, 32GB S… | Electronics | 7,499.00 | 4.10 | 313832 |

## Reviews & users

- The 10,588 review rows contain 9,255 unique reviews; 759 reviews are shown on more than one product (related listings).
- Almost every reviewer appears once: only 2.2% of 9,036 reviewers wrote more than one review.

![06_reviews_per_product](figures/06_reviews_per_product.png)

**Reviews per product**

| reviews_in_data | products |
| --- | --- |
| 1 | 2 |
| 2 | 11 |
| 3 | 7 |
| 4 | 8 |
| 5 | 9 |
| 6 | 6 |
| 7 | 10 |
| 8 | 1,295 |

## Correlations

- Apart from the two prices, the strongest relation is discounted_price vs discount_percentage (-0.36, weak).
- Price and rating show no clear relation (0.08); discount and rating no clear relation (-0.15).
- Correlation shows association only, not cause.

![07_correlation_heatmap](figures/07_correlation_heatmap.png)

**Correlation matrix**

| column | discounted_price | actual_price | discount_percentage | rating | rating_count |
| --- | --- | --- | --- | --- | --- |
| discounted_price | 1.00 | 0.94 | -0.36 | 0.08 | 0.15 |
| actual_price | 0.94 | 1.00 | -0.06 | 0.03 | 0.11 |
| discount_percentage | -0.36 | -0.06 | 1.00 | -0.15 | -0.13 |
| rating | 0.08 | 0.03 | -0.15 | 1.00 | 0.19 |
| rating_count | 0.15 | 0.11 | -0.13 | 0.19 | 1.00 |
