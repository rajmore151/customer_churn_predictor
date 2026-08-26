import pandas as pd
import numpy as np
import os

print("Initializing Corporate Churn Data Generation...")

np.random.seed(42)
n_samples = 10000

# Generate realistic customer features
# Tenure in months (1 to 72)
tenure = np.random.randint(1, 73, size=n_samples)

# Monthly charges ($20 to $120)
monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)

# Contract type (Month-to-month, One year, Two year)
contracts = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples, p=[0.5, 0.3, 0.2])

# Customer support tickets raised in the last 6 months (0 to 10)
support_tickets = np.random.poisson(lam=1.5, size=n_samples)

# Payment delays in days (0 to 30)
payment_delay = np.random.exponential(scale=3.0, size=n_samples).astype(int)

# ---------------------------------------------------------
# Define the Churn Logic (The hidden patterns the ML must find)
# ---------------------------------------------------------
# Start with a base churn probability
churn_prob = np.zeros(n_samples)

# 1. Month-to-month contracts have much higher churn risk
churn_prob += np.where(contracts == 'Month-to-month', 0.25, 0.0)

# 2. High support tickets severely increase churn risk
churn_prob += (support_tickets * 0.08)

# 3. Frequent payment delays increase risk
churn_prob += (payment_delay * 0.02)

# 4. Long tenure drastically reduces churn risk (Loyalty)
churn_prob -= (tenure * 0.005)

# Convert probabilities to actual 1/0 Churn labels
# Add some random noise so it isn't perfectly predictable
noise = np.random.normal(0, 0.1, n_samples)
final_prob = np.clip(churn_prob + noise, 0, 1)

# Set the threshold to create an imbalanced dataset (~18% churn rate)
churn = (final_prob > 0.45).astype(int)

# Create the DataFrame
df = pd.DataFrame({
    'customer_id': ['CUST_' + str(i).zfill(5) for i in range(1, n_samples + 1)],
    'tenure_months': tenure,
    'monthly_charges': np.round(monthly_charges, 2),
    'total_charges': np.round(tenure * monthly_charges, 2),
    'contract_type': contracts,
    'support_tickets': support_tickets,
    'payment_delay_days': payment_delay,
    'churn': churn
})

# Save to data directory
os.makedirs('data', exist_ok=True)
df.to_csv('data/corporate_churn_data.csv', index=False)

print("\n--- Dataset Summary ---")
print(f"Total Records: {len(df)}")
print(f"Features Generated: {df.shape[1]}")
print(f"Churn Rate: {df['churn'].mean() * 100:.1f}% (Highly Imbalanced)")
print("\nData successfully saved to data/corporate_churn_data.csv")