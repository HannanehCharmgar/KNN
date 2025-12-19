import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Setup
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

# ==================== 1. Create Synthetic DNA Methylation Dataset ====================
print("import numpy as np")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Setup
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

# ==================== 1. Create Synthetic DNA Methylation Dataset ====================
print(" Creating synthetic DNA methylation dataset...")

# Parameters
n_samples = 200  # Number of samples
n_genes = 50     # Number of genes/features
young_age = 35   # Young age threshold (below this)
old_age = 60     # Old age threshold (above this)

def create_dna_methylation_dataset(n_samples, n_genes):
    """
    Create synthetic DNA methylation dataset
    - methylation values: 0 to 1 (beta-values)
    - 0 = completely unmethylated
    - 1 = completely methylated
    """
    np.random.seed(42)
    
    # Random ages between 20 and 80 years
    ages = np.random.randint(20, 81, n_samples)
    
    # Labels: 0 = young (<35), 1 = old (>60)
    labels = np.where(ages < young_age, 0, np.where(ages > old_age, 1, -1))
    
    # Remove middle-aged samples (35-60)
    mask = labels != -1
    ages = ages[mask]
    labels = labels[mask]
    n_samples = len(ages)
    
    # Create methylation matrix (features)
    # Each row = individual, each column = CpG site
    methylation_data = np.zeros((n_samples, n_genes))
    
    for i in range(n_samples):
        age = ages[i]
        
        # For old individuals: higher methylation in some genes
        if labels[i] == 1:  # Old
            # Genes 0-15: age-dependent (high methylation)
            methylation_data[i, :15] = np.random.beta(a=2, b=1, size=15) * 0.8 + 0.2
            # Genes 15-30: age-dependent (low methylation)
            methylation_data[i, 15:30] = np.random.beta(a=1, b=2, size=15) * 0.3
            # Remaining genes: random
            methylation_data[i, 30:] = np.random.random(n_genes - 30)
        
        else:  # Young
            # Genes 0-15: low methylation in young
            methylation_data[i, :15] = np.random.beta(a=1, b=2, size=15) * 0.3
            # Genes 15-30: high methylation
            methylation_data[i, 15:30] = np.random.beta(a=2, b=1, size=15) * 0.8 + 0.2
            # Remaining genes: random
            methylation_data[i, 30:] = np.random.random(n_genes - 30)
    
    # Add noise
    methylation_data += np.random.normal(0, 0.05, methylation_data.shape)
    methylation_data = np.clip(methylation_data, 0, 1)  # Clip to [0, 1]
    
    return methylation_data, ages, labels

# Create dataset
X, ages, y = create_dna_methylation_dataset(n_samples, n_genes)
n_samples = len(y)

print(f" Dataset created successfully!")
print(f"   Number of samples: {n_samples}")
print(f"   Number of genes/features: {n_genes}")
print(f"   Young individuals (label 0): {np.sum(y == 0)}")
print(f"   Old individuals (label 1): {np.sum(y == 1)}")
print(f"   Average age of young: {ages[y == 0].mean():.1f} years")
print(f"   Average age of old: {ages[y == 1].mean():.1f} years")

# ==================== 2. Initial Data Visualization ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Age distribution
axes[0, 0].hist(ages[y == 0], alpha=0.7, label='Young', bins=15)
axes[0, 0].hist(ages[y == 1], alpha=0.7, label='Old', bins=15)
axes[0, 0].axvline(young_age, color='green', linestyle='--', alpha=0.7, label=f'Young threshold ({young_age}y)')
axes[0, 0].axvline(old_age, color='red', linestyle='--', alpha=0.7, label=f'Old threshold ({old_age}y)')
axes[0, 0].set_xlabel('Age (years)')
axes[0, 0].set_ylabel('Count')
axes[0, 0].set_title('Age Distribution of Samples')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Average methylation in two groups
young_mean = X[y == 0].mean(axis=0)
old_mean = X[y == 1].mean(axis=0)

axes[0, 1].plot(young_mean, label='Young average', alpha=0.7, linewidth=2)
axes[0, 1].plot(old_mean, label='Old average', alpha=0.7, linewidth=2)
axes[0, 1].fill_between(range(n_genes), young_mean, old_mean, alpha=0.2)
axes[0, 1].set_xlabel('Gene/CpG Site Index')
axes[0, 1].set_ylabel('Methylation Value')
axes[0, 1].set_title('Methylation Pattern in Age Groups')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Methylation difference between groups
diff = old_mean - young_mean
colors = ['red' if d > 0 else 'blue' for d in diff]
axes[1, 0].bar(range(n_genes), diff, color=colors, alpha=0.7)
axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.5)
axes[1, 0].set_xlabel('Gene Index')
axes[1, 0].set_ylabel('Difference (Old - Young)')
axes[1, 0].set_title('Methylation Difference Between Age Groups')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Heatmap of random samples
samples_to_show = min(20, n_samples)
sample_indices = np.random.choice(n_samples, samples_to_show, replace=False)
sample_data = X[sample_indices]
sample_labels = y[sample_indices]

# Sort by age group
sort_idx = np.argsort(sample_labels)
sample_data = sample_data[sort_idx]
sample_labels = sample_labels[sort_idx]

heatmap_data = pd.DataFrame(sample_data)
heatmap_data['Age Group'] = ['Young' if label == 0 else 'Old' for label in sample_labels]
heatmap_data = heatmap_data.set_index('Age Group')

sns.heatmap(heatmap_data.T.iloc[:20], ax=axes[1, 1], cmap='RdYlBu_r', 
            cbar_kws={'label': 'Methylation Value'})
axes[1, 1].set_title('Heatmap of Random Samples (First 20 Genes)')
axes[1, 1].set_xlabel('Samples')
axes[1, 1].set_ylabel('Genes')

plt.tight_layout()
plt.show()

# ==================== 3. Prepare Data for Model ====================
print("\n🔧 Preparing data for model...")

# Scale all data for PCA visualization
X_scaled = StandardScaler().fit_transform(X)

# Split data into train/test sets
X_train, X_test, y_train, y_test, ages_train, ages_test = train_test_split(
    X, y, ages, test_size=0.3, random_state=42, stratify=y
)

print(f"   Training data: {X_train.shape[0]} samples")
print(f"   Testing data: {X_test.shape[0]} samples")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================== 4. Train KNN Model ====================
print("\n Training KNN model...")

# Test different k values
k_values = range(1, 15)
train_scores = []
test_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    
    train_scores.append(knn.score(X_train_scaled, y_train))
    test_scores.append(knn.score(X_test_scaled, y_test))

# Find best k
best_k = k_values[np.argmax(test_scores)]
print(f"   Best k value: {best_k}")

# Train model with best k
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)

# Predictions
y_pred = knn_best.predict(X_test_scaled)
y_pred_proba = knn_best.predict_proba(X_test_scaled)[:, 1]

# ==================== 5. Evaluate Model ====================
print("\n Model Evaluation:")

# Overall accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"   Overall accuracy: {accuracy:.3f}")

# Classification report
print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Young', 'Old']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(" Confusion Matrix:")
print(cm)

# ==================== 6. Visualization of Results ====================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Plot 1: Optimal k selection
axes[0, 0].plot(k_values, train_scores, 'o-', label='Training Accuracy', linewidth=2)
axes[0, 0].plot(k_values, test_scores, 's-', label='Testing Accuracy', linewidth=2)
axes[0, 0].axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'Best k={best_k}')
axes[0, 0].set_xlabel('Number of Neighbors (k)')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].set_title('Optimal k Selection for KNN')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
            xticklabels=['Pred Young', 'Pred Old'],
            yticklabels=['True Young', 'True Old'])
axes[0, 1].set_title('Confusion Matrix')
axes[0, 1].set_ylabel('True Label')
axes[0, 1].set_xlabel('Predicted Label')

# Plot 3: Age vs predictions
correct_idx = (y_pred == y_test)
incorrect_idx = (y_pred != y_test)

axes[0, 2].scatter(ages_test[correct_idx], y_pred[correct_idx], 
                   alpha=0.7, label='Correct', s=100, edgecolors='green', linewidth=2)
axes[0, 2].scatter(ages_test[incorrect_idx], y_pred[incorrect_idx], 
                   alpha=0.7, label='Incorrect', s=100, edgecolors='red', linewidth=2, marker='X')
axes[0, 2].axvline(young_age, color='green', linestyle='--', alpha=0.5, label='Young threshold')
axes[0, 2].axvline(old_age, color='red', linestyle='--', alpha=0.5, label='Old threshold')
axes[0, 2].set_xlabel('True Age (years)')
axes[0, 2].set_ylabel('Prediction (0=Young, 1=Old)')
axes[0, 2].set_title('Predictions vs True Age')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# Plot 4: Probability of being "Old"
axes[1, 0].scatter(ages_test, y_pred_proba, c=y_test, cmap='coolwarm', 
                   alpha=0.7, s=100, edgecolors='black')
axes[1, 0].axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Threshold')
axes[1, 0].axvline(young_age, color='green', linestyle='--', alpha=0.5)
axes[1, 0].axvline(old_age, color='red', linestyle='--', alpha=0.5)
axes[1, 0].set_xlabel('True Age (years)')
axes[1, 0].set_ylabel('Probability of "Old" Class')
axes[1, 0].set_title('Model Prediction Probabilities')
axes[1, 0].grid(True, alpha=0.3)

# Plot 5: PCA visualization (2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

axes[1, 1].scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], 
                   alpha=0.7, label='Young', s=80)
axes[1, 1].scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], 
                   alpha=0.7, label='Old', s=80)
axes[1, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
axes[1, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
axes[1, 1].set_title('PCA Visualization of DNA Methylation Data')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Plot 6: Error rate by age
error_by_age = []
age_bins = np.arange(20, 81, 5)

for i in range(len(age_bins)-1):
    mask = (ages_test >= age_bins[i]) & (ages_test < age_bins[i+1])
    if np.sum(mask) > 0:
        error_rate = 1 - accuracy_score(y_test[mask], y_pred[mask])
        error_by_age.append(error_rate)
    else:
        error_by_age.append(0)

age_centers = (age_bins[:-1] + age_bins[1:]) / 2
axes[1, 2].bar(age_centers, error_by_age, width=4, alpha=0.7, color='orange')
axes[1, 2].set_xlabel('Age (years)')
axes[1, 2].set_ylabel('Error Rate')
axes[1, 2].set_title('Error Rate Across Age Groups')
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==================== 7. Feature Importance Analysis ====================
print("\n🔍 Analyzing most important features (genes):")

# Calculate feature importance based on mean difference
feature_importance = np.abs(old_mean - young_mean)
top_features = np.argsort(feature_importance)[-10:]  # Top 10 features

print(" Top 10 genes with largest difference between age groups:")
for i, idx in enumerate(top_features[::-1]):  # From highest to lowest
    diff = old_mean[idx] - young_mean[idx]
    direction = "higher in old" if diff > 0 else "lower in old"
    print(f"   {i+1}. Gene {idx+1}: difference={diff:.3f} ({direction})")

# Visualize important features
plt.figure(figsize=(12, 6))
plt.barh(range(len(top_features)), feature_importance[top_features])
plt.yticks(range(len(top_features)), [f'Gene {idx+1}' for idx in top_features])
plt.xlabel('Importance (absolute difference)')
plt.title('Most Important Genes for Age Classification')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

# ==================== 8. Final Results and Conclusion ====================
print("\n" + "="*50)
print(" FINAL RESULTS:")
print("="*50)
print(f"KNN model with k={best_k} achieved {accuracy:.2%} accuracy")
print("in classifying young vs old individuals based on DNA methylation.")

print("\n KEY FINDINGS:")
print(f"1. Optimal k value: {best_k}")
print(f"2. Test accuracy: {accuracy:.2%}")
print(f"3. Important features: {np.sum(feature_importance > 0.1)} genes with significant difference")
print(f"4. Highest error rate: age {age_centers[np.argmax(error_by_age)]:.0f} years")

# Predictions for new samples
print("\n Predictions for New Samples:")
print("="*50)

# Create new synthetic samples
new_samples = np.array([
    np.random.beta(a=1, b=2, size=n_genes) * 0.3 + 0.1,  # Young pattern
    np.random.beta(a=2, b=1, size=n_genes) * 0.8 + 0.1,  # Old pattern
    np.random.random(n_genes)  # Ambiguous pattern
])

new_samples_scaled = scaler.transform(new_samples)
new_predictions = knn_best.predict(new_samples_scaled)
new_probas = knn_best.predict_proba(new_samples_scaled)

for i in range(len(new_samples)):
    age_group = "Young" if new_predictions[i] == 0 else "Old"
    confidence = new_probas[i, new_predictions[i]] * 100
    print(f"Sample {i+1}: Prediction = {age_group} | Confidence = {confidence:.1f}%")

print("\n PROJECT COMPLETED! KNN model successfully trained for age classification based on DNA methylation. Creating synthetic DNA methylation dataset...")
