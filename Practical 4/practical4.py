import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage


# 1. Load Dataset

<<<<<<< HEAD
df = pd.read_csv("employee_data.csv")
=======
df = pd.read_csv("employee_dataset.csv")
>>>>>>> 21ee613 (Practical 4 to 8)

print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)


# 2. Select Features

X = df[["Age", "Monthly Salary", "Working Hours"]]


# 3. Standardize Features

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardized Data:")
print(X_scaled[:5])


# 4. Elbow Method

inertia = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia.append(model.inertia_)


plt.figure()

plt.plot(range(2, 11), inertia, marker="o")

plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.show()


# 5. K-Means Clustering

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["KMeans_Cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means Cluster Counts:")
print(df["KMeans_Cluster"].value_counts())


# 6. K-Means Silhouette Score

kmeans_score = silhouette_score(
    X_scaled,
    df["KMeans_Cluster"]
)

print("\nK-Means Silhouette Score:")
print(kmeans_score)


# 7. K-Means Visualization

plt.figure()

plt.scatter(
    df["Age"],
    df["Monthly Salary"],
    c=df["KMeans_Cluster"]
)

plt.xlabel("Age")
plt.ylabel("Monthly Salary")
plt.title("K-Means Clustering")

plt.show()


# 8. Agglomerative Hierarchical Clustering

hierarchical = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

df["Hierarchical_Cluster"] = hierarchical.fit_predict(
    X_scaled
)

print("\nHierarchical Cluster Counts:")
print(df["Hierarchical_Cluster"].value_counts())


# 9. Hierarchical Silhouette Score

hierarchical_score = silhouette_score(
    X_scaled,
    df["Hierarchical_Cluster"]
)

print("\nHierarchical Silhouette Score:")
print(hierarchical_score)


# 10. Hierarchical Visualization

plt.figure()

plt.scatter(
    df["Age"],
    df["Monthly Salary"],
    c=df["Hierarchical_Cluster"]
)

plt.xlabel("Age")
plt.ylabel("Monthly Salary")
plt.title("Agglomerative Hierarchical Clustering")

plt.show()


# 11. Dendrogram

linked = linkage(
    X_scaled,
    method="ward"
)

plt.figure(figsize=(10, 6))

dendrogram(linked)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Employees")
plt.ylabel("Distance")

plt.show()


# 12. Compare Models

print("\n========== MODEL COMPARISON ==========")

print("K-Means Silhouette Score:",
      kmeans_score)

print("Hierarchical Silhouette Score:",
      hierarchical_score)


if kmeans_score > hierarchical_score:

    print("\nK-Means gave better clustering performance.")

else:

    print("\nAgglomerative Hierarchical Clustering gave better clustering performance.")