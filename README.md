# Machine Learning Experiments

A collection of Python notebooks and scripts exploring how machine learning models behave as the data, features, and training choices change. The focus is on model assumptions, evaluation, and trade-offs between performance and interpretability.

The repository brings together worked examples from books and courses, standalone experiments, and notes on what the results show.

## Repository Structure

| Directory | What you'll find |
| --- | --- |
| [Supervised-Learning](Supervised-Learning/) | Applied classification and model evaluation |
| [Unsupervised-Learning](Unsupervised-Learning/) | Hierarchical clustering and customer segmentation |
| [Grokking-Deep-Learning](Grokking-Deep-Learning/) | NumPy implementations of neural network predictions and weight updates |
| [Neural-Networks](Neural-Networks/) | Gradient descent, backpropagation, and image classification |
| [Review](Review/) | Short examples covering data preparation, regression, classification, and k-means |
| [pros-cons](pros-cons/) | Exercises on model assumptions, evaluation, ensembles, and tuning |
| [Hugging-Face-Models](Hugging-Face-Models/) | Pretrained models for text, speech, audio, and images |
| [Numpy-Pandas-Matplotlib](Numpy-Pandas-Matplotlib/) | Data analysis, visualization, and scientific Python practice |
| [Python review](Python%20review/) | Python fundamentals and practice |

## Where to Start

- Follow a simple neural network as it updates its weights, first on one observation and then on the full dataset. [Grokking Deep Learning, Chapter 6](Grokking-Deep-Learning/chapter06.ipynb)
- Trace a classification workflow from preparing Titanic passenger data to training a model and inspecting feature importance. [Random forest example](Review/06-random-forests.py)
- Explore how unsupervised learning can group customers by their purchasing patterns. [Customer segmentation notebook](Unsupervised-Learning/Identify_Customer_Segments.ipynb)

## Running the Examples

Open `.ipynb` files in Jupyter and run the cells in order. Python scripts can be run individually. Check each example's imports and data paths before running it. Some examples fetch public datasets or download pretrained models.

Datasets, random seeds, and evaluation choices are documented in the examples where applicable.

## Status

This is an evolving working collection. Individual examples range from short exercises to more complete analyses.