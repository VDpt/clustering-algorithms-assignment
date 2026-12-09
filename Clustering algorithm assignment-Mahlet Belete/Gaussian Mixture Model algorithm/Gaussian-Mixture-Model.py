
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# Create dataset
data = {
    'maths': [20, 30, 30, 80, 90, 80],
    'c++ programming': [30, 30, 40, 70, 80, 90]
}

df = pd.DataFrame(data)

# Select features
x = df[['maths', 'c++ programming']]

# Create GMM model
gmm = GaussianMixture(
    n_components=2,
    random_state=42
)

# Train the model
df['cluster'] = gmm.fit_predict(x)

# Display cluster assignments
print(df)

# Display membership probabilities
print("\nCluster Probabilities:")
print(gmm.predict_proba(x))

# Visualize clusters
plt.scatter(
    x['maths'],
    x['c++ programming'],
    c=df['cluster'],
    s=100
)

plt.xlabel('Maths')
plt.ylabel('C++ Programming')
plt.title('Gaussian Mixture Model Clustering')
plt.show()
