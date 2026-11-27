
# Support Vector Machine (SVM)

## 1. What is SVM?

Support Vector Machine (SVM) is a supervised Machine Learning algorithm used for classification and regression.

It finds the optimal decision boundary, called a hyperplane, that separates data points belonging to different classes.

SVM aims to maximize the margin between the decision boundary and the nearest data points from each class.

These nearest data points are called **support vectors**.

## 2. How SVM Works

1. Plot the training data points in a feature space.
2. Find a hyperplane that separates the different classes.
3. Identify the closest data points to the hyperplane.
4. Maximize the margin between the hyperplane and these support vectors.
5. Use the learned decision boundary to classify new data points.

### Important Terms

| Term | Description |
|---|---|
| Hyperplane | Decision boundary that separates classes |
| Support Vectors | Data points closest to the decision boundary |
| Margin | Distance between the hyperplane and the nearest support vectors |
| Maximum Margin | The largest possible margin for the chosen decision boundary |
| Kernel | Function that allows SVM to learn non-linear decision boundaries |

## 3. Types of SVM

### Linear SVM

Used when data can be separated using a straight line or a linear hyperplane.

### Non-Linear SVM

Used when data cannot be separated effectively using a linear boundary.

It uses kernel functions to learn complex decision boundaries.

## 4. The Kernel Trick

The kernel trick allows SVM to model non-linear relationships by implicitly representing data in a higher-dimensional feature space.

Instead of explicitly transforming the data, a kernel calculates similarities between data points.

### Common Kernel Functions

| Kernel | Description |
|---|---|
| Linear | Suitable for approximately linearly separable data |
| Polynomial | Models polynomial relationships |
| RBF | Radial Basis Function; commonly used for non-linear data |
| Sigmoid | Uses a sigmoid-based similarity function |

The RBF kernel is a common starting point when the relationship between features and classes is unknown.

## 5. Hard Margin and Soft Margin

### Hard Margin SVM

- Requires the training data to be perfectly separable.
- Does not allow classification errors.
- Sensitive to noise and outliers.

### Soft Margin SVM

- Allows some points to be misclassified or fall inside the margin.
- Usually more practical for real-world datasets.
- Controlled by the regularization parameter C.

## 6. Important Hyperparameters

| Parameter | Description |
|---|---|
| C | Controls the trade-off between margin size and classification errors |
| kernel | Specifies the kernel function |
| gamma | Controls the influence of individual training samples for RBF, polynomial, and sigmoid kernels |
| degree | Degree of the polynomial kernel |
| class_weight | Adjusts the importance of different classes |

### Understanding C

- Small C: Allows more classification errors and encourages a wider margin.
- Large C: Penalizes classification errors more heavily and encourages a narrower margin.

### Understanding Gamma

For the RBF kernel:

- Small gamma: Each training point has a wider influence, producing smoother decision boundaries.
- Large gamma: Each training point has a narrower influence, potentially producing complex boundaries.

## 7. Feature Scaling

Feature scaling is important for SVM because it relies on distances and dot products.

Features with larger numerical ranges can disproportionately influence the model.

StandardScaler is commonly used to standardize features before training.

Scaling should be fitted only on the training data to avoid data leakage.

## 8. Advantages and Disadvantages

### Advantages

- Effective in high-dimensional feature spaces.
- Works well with small and medium-sized datasets.
- Can model both linear and non-linear relationships.
- Uses support vectors to define the decision boundary.

### Disadvantages

- Training can be slow on large datasets.
- Sensitive to feature scaling and hyperparameter choices.
- Can be difficult to interpret with complex kernels.
- Performance may decrease when classes overlap significantly.

## 9. Python Implementation

### SVM Classification using the Iris Dataset

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create a pipeline with scaling and SVM
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

## 10. SVM for Regression

Support Vector Regression (SVR) is the regression version of SVM.

Instead of separating classes, SVR tries to predict continuous values while keeping prediction errors within a specified tolerance, called epsilon.

```python
from sklearn.svm import SVR

model = SVR(kernel="rbf", C=100, epsilon=0.1)
```

## 11. Time Complexity

SVM training can become computationally expensive as the number of training samples increases.

- Training complexity depends on the solver, kernel, and dataset.
- Kernel-based SVMs can require substantial memory for large datasets.
- Prediction depends on the number of support vectors and the number of features.

Linear SVM implementations such as LinearSVC can be more suitable for large, high-dimensional datasets.

## 12. Key Takeaways

- SVM is a supervised learning algorithm.
- It finds a decision boundary that maximizes the margin.
- Support vectors determine the position of the decision boundary.
- Kernel functions allow SVM to learn non-linear relationships.
- C and gamma are important hyperparameters.
- Feature scaling is essential for effective SVM performance.
- SVM can be used for both classification and regression.

---

**Next:** Experiment with Linear, RBF, and Polynomial kernels and compare their performance using different values of C and gamma.
