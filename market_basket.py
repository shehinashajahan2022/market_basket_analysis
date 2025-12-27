import pandas as pd  # Import the pandas library
import matplotlib.pyplot as plt
import seaborn as sns

# Load the CSV file
df = pd.read_csv('transactions.csv')

# Display the first 5 rows of the data
print(df.head())
# Convert 'Items' column into a list of items per transaction
transactions = df['Items'].apply(lambda x: x.split(',')).tolist()

# Print the converted transactions
print(transactions)
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

# Initialize the encoder
te = TransactionEncoder()

# Fit the transactions and transform into a one-hot encoded array
te_ary = te.fit(transactions).transform(transactions)

# Convert to DataFrame
df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

# Show the encoded data
print(df_encoded)
from mlxtend.frequent_patterns import apriori, association_rules
# Find frequent itemsets with minimum support of 50%
frequent_itemsets = apriori(df_encoded, min_support=0.5, use_colnames=True)

# Show the frequent itemsets
print("Frequent Itemsets:")
print(frequent_itemsets)
# Generate association rules from frequent itemsets
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Show the rules
print("Association Rules:")
print(rules)
strong_rules = rules[rules['confidence'] >= 0.7]
print("Strong Rules:")
print(strong_rules)

# Print top 5 rules for business insights
print("Top 5 Business Insights:")
top_rules = rules.sort_values('lift', ascending=False).head(5)
for i, row in top_rules.iterrows():
    print(f"Rule: If a customer buys {list(row['antecedents'])}, "
          f"they are likely to buy {list(row['consequents'])} "
          f"with confidence {row['confidence']:.2f} and lift {row['lift']:.2f}")

