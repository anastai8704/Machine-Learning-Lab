# Machine Learning Practicals

MCA Semester 3 Python coursework covering preprocessing, supervised and unsupervised learning, association rules, reinforcement-learning concepts and neural networks.

## Practical index

| Exercise | Topic |
| --- | --- |
| [1](Practical%201/) | Attendance dataset preprocessing |
| [2](Practical%202/) | Simple linear regression |
| [3](Practical%203/) | Multiple and polynomial regression; tree-based regressors |
| [4](Practical%204/) | K-means, elbow method, hierarchical clustering and silhouette scores |
| [5](Practical%205/) | Apriori and association rules |
| [6](Practical%206/) | Advertising bandit exercises |
| [7](Practical%207/) | ANN classification with scikit-learn |
| [8](Practical%208/) | CNN image classification with TensorFlow |

## Run locally

Use a Python version supported by the selected libraries. Create a virtual environment and activate it before installing dependencies.

```bash
python -m venv .venv
# Activate the environment for your operating system
python -m pip install pandas numpy matplotlib scikit-learn scipy mlxtend
cd "Practical 1"
python practical1.py
```

Practical 8 additionally requires TensorFlow (`python -m pip install tensorflow`) and the included fruit dataset directory. Run each script from its own practical directory. Keep datasets intact; some scripts generate files or train models.

Academic examples only. Dataset provenance, model metrics and full execution have not been independently validated.
