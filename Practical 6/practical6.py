# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 13:34:42 2026

@author: Lenovo
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("ads_CTR.csv")

print("Dataset:")
print(df.head())

# Number of ads and rounds
n_ads = df.shape[1]
n_rounds = len(df)

# --------------------------------------------------
# 1. Upper Confidence Bound (UCB)
# --------------------------------------------------

counts_ucb = np.zeros(n_ads)
rewards_ucb = np.zeros(n_ads)

selected_ucb = []
total_reward_ucb = 0

for t in range(n_rounds):

    # Select each ad once initially
    if t < n_ads:
        ad = t
    else:
        average_reward = rewards_ucb / counts_ucb

        confidence = np.sqrt(
            2 * np.log(t + 1) / counts_ucb
        )

        ucb_values = average_reward + confidence
        ad = np.argmax(ucb_values)

    # Observe reward from dataset
    reward = df.iloc[t, ad]

    # Update counts and rewards
    counts_ucb[ad] += 1
    rewards_ucb[ad] += reward

    selected_ucb.append(ad + 1)
    total_reward_ucb += reward


# --------------------------------------------------
# 2. Thompson Sampling
# --------------------------------------------------

success = np.zeros(n_ads)
failure = np.zeros(n_ads)

selected_ts = []
total_reward_ts = 0

for t in range(n_rounds):

    # Sample a probability for each ad
    samples = np.random.beta(
        success + 1,
        failure + 1
    )

    # Select ad with highest sampled probability
    ad = np.argmax(samples)

    # Observe reward
    reward = df.iloc[t, ad]

    # Update success or failure
    if reward == 1:
        success[ad] += 1
    else:
        failure[ad] += 1

    selected_ts.append(ad + 1)
    total_reward_ts += reward


# --------------------------------------------------
# Results
# --------------------------------------------------

print("\nUCB Results")
print("Total Clicks:", int(total_reward_ucb))
print("Ad Selection Counts:", counts_ucb.astype(int))
print("Most Selected Ad:", np.argmax(counts_ucb) + 1)

print("\nThompson Sampling Results")
print("Total Clicks:", int(total_reward_ts))
print("Ad Selection Counts:", np.bincount(
    selected_ts, minlength=n_ads + 1
)[1:])
print("Most Selected Ad:", np.argmax(
    np.bincount(selected_ts, minlength=n_ads + 1)[1:]
) + 1)


# --------------------------------------------------
# Compare algorithms
# --------------------------------------------------

print("\nComparison")
print("UCB Total Clicks:", int(total_reward_ucb))
print("Thompson Sampling Total Clicks:", int(total_reward_ts))

if total_reward_ucb > total_reward_ts:
    print("UCB collected more clicks.")
elif total_reward_ts > total_reward_ucb:
    print("Thompson Sampling collected more clicks.")
else:
    print("Both algorithms collected equal clicks.")


# --------------------------------------------------
# Visualization
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.bar(
    ["UCB", "Thompson Sampling"],
    [total_reward_ucb, total_reward_ts]
)

plt.title("Comparison of Total Clicks")
plt.xlabel("Algorithm")
plt.ylabel("Total Clicks")
plt.show()