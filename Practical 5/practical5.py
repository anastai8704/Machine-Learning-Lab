import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Load dataset
df = pd.read_csv("market_basket.csv")

print("Dataset:")
print(df.head())

# Convert transactions into one-hot encoding
basket = df.groupby(["Transaction", "Item"])["Item"].count().unstack().fillna(0)

basket = basket.map(lambda x: x > 0)

# Find frequent itemsets
frequent_items = apriori(
    basket,
    min_support=0.2,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_items)

# Generate association rules
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.5
)

print("\nAssociation Rules:")
print(rules[[
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift"
]])

# Sort rules
rules = rules.sort_values(
    by=["confidence", "lift"],
    ascending=False
)

print("\nSorted Rules:")
print(rules[[
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift"
]].to_string(index=False))