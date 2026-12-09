
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import pairwise_distances

# Create dataset
data = {
    'maths': [20, 30, 30, 80, 90, 80],
    'c++ programming': [30, 30, 40, 70, 80, 90]
}

df = pd.DataFrame(data)

# Select features
x = df[['maths', 'c++ programming']]

# Calculate distance matrix
distance_matrix = pairwise_distances(x, metric='euclidean')

# Create K-Medoids model (PAM)
def k_medoids(distance_matrix, k):

    n = len(distance_matrix)

    # Select initial medoids
    np.random.seed(42)
    medoids = np.random.choice(n, k, replace=False)

    # Calculate total distance
    def calculate_cost(medoids):
        distances = distance_matrix[:, medoids]
        return np.sum(np.min(distances, axis=1))

    current_cost = calculate_cost(medoids)

    # Optimize medoids
    for iteration in range(100):

        best_cost = current_cost
        best_medoids = medoids.copy()

        for i in range(k):

            for candidate in range(n):

                if candidate not in medoids:

                    new_medoids = medoids.copy()
                    new_medoids[i] = candidate

                    new_cost = calculate_cost(new_medoids)

                    if new_cost < best_cost:
                        best_cost = new_cost
                        best_medoids = new_medoids.copy()

        if best_cost >= current_cost:
            break

        medoids = best_medoids
        current_cost = best_cost

    # Assign clusters
    distances = distance_matrix[:, medoids]
    labels = np.argmin(distances, axis=1)

    return labels, medoids


# Train the model
labels, medoid_indices = k_medoids(distance_matrix, 2)

df['cluster'] = labels

# Display cluster assignments
print(df)

# Get actual medoid values
medoids = x.iloc[medoid_indices].values

# Visualize clusters
plt.scatter(
    x['maths'],
    x['c++ programming'],
    c=df['cluster'],
    s=100
)

# Plot medoids
plt.scatter(
    medoids[:, 0],
    medoids[:, 1],
    marker='X',
    s=250,
    color='red',
    label='Medoids'
)

plt.xlabel('Maths')
plt.ylabel('C++ Programming')
plt.title('K-Medoids Clustering')
plt.legend()
plt.show()
