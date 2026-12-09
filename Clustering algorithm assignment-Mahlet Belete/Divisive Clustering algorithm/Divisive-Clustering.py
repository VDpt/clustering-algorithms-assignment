
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import BisectingKMeans

# Create dataset
data = {
    'maths': [20, 30, 30, 80, 90, 80],
    'c++ programming': [30, 30, 40, 70, 80, 90]
}

df = pd.DataFrame(data)

# Select features
x = df[['maths', 'c++ programming']]

# Create Divisive model
model = BisectingKMeans(
    n_clusters=2,
    random_state=42
)

# Train the model
df['cluster'] = model.fit_predict(x)

# Display cluster assignments
print(df)

# Visualize clusters
plt.scatter(
    x['maths'],
    x['c++ programming'],
    c=df['cluster'],
    s=100
)

# Plot cluster centers
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    marker='X',
    s=250,
    color='red',
    label='Cluster Centers'
)

plt.xlabel('Maths')
plt.ylabel('C++ Programming')
plt.title('Divisive Clustering')
plt.legend()
plt.show()
