
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering

# Create dataset
data = {
    'maths': [20, 30, 30, 80, 90, 80],
    'c++ programming': [30, 30, 40, 70, 80, 90]
}

df = pd.DataFrame(data)

# Select features
x = df[['maths', 'c++ programming']]

# Create Spectral Clustering model
model = SpectralClustering(
    n_clusters=2,
    affinity='nearest_neighbors',
    n_neighbors=2,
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
    s=100,
    cmap='viridis'
)

plt.xlabel('Maths')
plt.ylabel('C++ Programming')
plt.title('Spectral Clustering')
plt.show()
