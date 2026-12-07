#ISM2411 Capstone - Retail Store Sales Analysis
#Author: Maya Sitchinava
#Date: 12/06/2026

#Initial Inspection Findings (Raw Data: 5,000 rows, 6 columns):
#1. Column names contain spaces and capital letters.
#2. Missing values: 17 in Order Date, 134 in Region, 107 in Quantity Sold.
#3. Order Date includes mixed valid formats (MM/DD/YYYY, Month D YYYY) plus 24 invalid entries ('pending', 'TBD', 'unknown', '00/00/0000', '2025-13-01', '2025-02-30').
#4. Unit Price is stored as text with '$' and ',' symbols, including 148 negative values representing customer returns.
#5. Quantity Sold contains impossible values: 3 rows with 9999 and 24 rows with 0.
#6.Product Category has inconsistent capitalization, extra spaces, and two misspellings ('Electronix' and 'Furnitu Re').
#7. Dataset contains 40 exact duplicate rows.

#Business Questions:
#1. Which product category drives the most revenue, and what share of total sales does it represent?
#2. How do Corporate, Consumer, and Home Office segments differ in average order value and total revenue?
#3. Is there a seasonal pattern in monthly revenue across 2025 compared to the annual monthly average?
#4. Which product categories account for the highest volume and dollar cost of returns?

#AI Disclosure: Used Gemini to look up pandas and matplotlib syntax and formatting options for data cleaning and chart styling 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# 1. Load
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values:\n", df.isnull().sum())

# 2. Clean 
# Standardize column names to snake_case for consistent indexing
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse valid mixed date formats and coerce invalid text/dates ('TBD', '2025-13-01', etc.) to NaT
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")

# Drop rows with missing or invalid order_date because sales cannot be placed on a timeline
df = df.dropna(subset=["order_date"])

# Strip currency symbols ('$' and ',') and convert unit_price to numeric float
df["unit_price"] = (
    df["unit_price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)
# Separate negative unit_price rows (returns) before filtering main table to forward sales
returns_df = df[df["unit_price"] < 0].copy()
df = df[df["unit_price"] >= 0]

# Remove impossible placeholder quantities (9999) and zero-unit rows (0)
df = df[(df["quantity_sold"] != 9999) & (df["quantity_sold"] != 0)]

# Fill missing quantity_sold with median (2.0) to preserve valid rows without skewing the mean
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Label missing regions as 'Unknown' rather than dropping 130 valid sales rows
df["region"] = df["region"].fillna("Unknown")

# Normalize whitespace and casing in product_category, then fix remaining misspellings
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Drop exact duplicate rows to prevent double counting transactions
df = df.drop_duplicates()
print("\nClean shape:", df.shape)

# 3. Derived Columns 
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

#4. Descriptive summary 
print("\nDescriptive stats (clean):")
print(df.describe())
print(f"\nTotal Forward Revenue: ${df['revenue'].sum():,.2f}")

#5. Business Question 1: Revenue by Category
# Question 1: Which product category drives the most revenue, and what share of total sales does it represent?
cat_rev = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
cat_pct = (cat_rev / cat_rev.sum()) * 100
print("\nQ1 — Revenue by Category:")
for cat, rev in cat_rev.items():
    print(f"  {cat}: ${rev:,.2f} ({cat_pct[cat]:.1f}%)")

plt.figure(figsize=(10, 5))
cat_rev.plot(kind="bar", color="#1f4e78")
plt.title("Total Forward Revenue by Product Category (2025)")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Electronics generated $830,518.13 (41.0% of total forward revenue), more than double runner-up Furniture ($345,778.02, 17.1%).

#6. Business Question 2: Customer Segments
# Question 2: How do Corporate, Consumer, and Home Office segments differ in average order value and total revenue?
seg_summary = (
    df.groupby("customer_segment")
    .agg(
        order_count=("revenue", "count"),
        total_revenue=("revenue", "sum"),
        avg_order_value=("revenue", "mean"),
        avg_units=("quantity_sold", "mean"),
    )
    .sort_values("total_revenue", ascending=False)
)
print("\nQ2 — Customer Segment Performance:\n", seg_summary.round(2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
seg_summary["total_revenue"].plot(kind="bar", ax=axes[0], color="#2e75b6")
axes[0].set_title("Total Revenue by Customer Segment")
axes[0].set_xlabel("Customer Segment")
axes[0].set_ylabel("Total Revenue ($)")
axes[0].tick_params(axis="x", rotation=0)

seg_summary["avg_order_value"].plot(kind="bar", ax=axes[1], color="#5b9bd5")
axes[1].set_title("Average Order Value by Customer Segment")
axes[1].set_xlabel("Customer Segment")
axes[1].set_ylabel("Average Order Value ($)")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("charts/q2_customer_segments.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Corporate customers drove the most revenue ($977,552.87 across 1,501 orders) with an average order value of $651.27—more than double Consumer's $319.15 average.

# 7. Business Question 3: Monthly Seasonality
# Question 3: Is there a seasonal pattern in monthly revenue across 2025 compared to the annual monthly average?
monthly_rev = df.groupby("month")["revenue"].sum()
monthly_avg = monthly_rev.mean()
print("\nQ3 — Monthly Revenue:\n", monthly_rev.round(2))
print(f"Average Monthly Revenue: ${monthly_avg:,.2f}")

plt.figure(figsize=(10, 4.5))
plt.plot(monthly_rev.index, monthly_rev.values, marker="o", linewidth=2.5, color="#1f4e78", label="Monthly Revenue")
plt.axhline(monthly_avg, color="#c00000", linestyle="--", linewidth=1.5, label=f"Monthly Average (${monthly_avg:,.0f})")
plt.title("Monthly Revenue Trend vs. Annual Monthly Average (2025)")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Revenue ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Revenue climbed steadily from a January low of $123,576.64 to a December peak of $216,243.15 (+28.0% above the $168,926.53 monthly average), with Q4 generating 30.7% of annual sales.

#7B Business Question 4: Product returns impact
#Question 4: Which product categories account for the highest volume and dollar cost of returns?
returns_df["quantity_sold"] = returns_df["quantity_sold"].fillna(2.0)
returns_df = returns_df[(returns_df["quantity_sold"] != 9999) & (returns_df["quantity_sold"] != 0)]
returns_df["product_category"] = returns_df["product_category"].str.strip().str.title().replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
returns_df = returns_df.drop_duplicates()
returns_df["return_cost"] = returns_df["unit_price"].abs() * returns_df["quantity_sold"]

ret_summary = (
    returns_df.groupby("product_category")
    .agg(return_orders=("return_cost", "count"), total_return_cost=("return_cost", "sum"))
    .sort_values("total_return_cost", ascending=False)
)
print("\nQ4 — Returns by Category:\n", ret_summary.round(2))
print(f"Total Return Cost: ${returns_df['return_cost'].sum():,.2f}")

plt.figure(figsize=(10, 4.5))
ret_summary["total_return_cost"].plot(kind="bar", color="#c55a11")
plt.title("Total Return Dollar Cost by Product Category (2025)")
plt.xlabel("Product Category")
plt.ylabel("Return Cost ($)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q4_returns_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Furniture accounted for 54 of the 146 return transactions (37.0%) and $22,364.53 of the $39,752.69 total return cost (56.3%), far exceeding any other category.

#8. Save clean data
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
