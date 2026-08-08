# SVM Text Classification Dashboard

## Project Overview

The SVM Text Classification Dashboard is a comprehensive machine learning system designed to perform binary text classification specifically distinguishing between legitimate messages (Ham) and unwanted messages (Spam). This project serves as an in-depth implementation of Support Vector Machines (SVM) built from the ground up, providing a comparative analysis of different optimization strategies and loss functions against industry-standard reference models. The application features a real-time web dashboard that monitors the training process, visualizes model convergence, and provides an interactive interface for live message classification.

## Core Architecture

The architecture of this project is separated into a high-performance Python backend handling the mathematical optimization and data processing, and a responsive frontend delivering real-time updates to the user. The communication between the backend and frontend leverages Server-Sent Events (SSE) to stream training logs and metrics instantly, creating an engaging and transparent view into the model training lifecycle.

## Theoretical Background and Model Implementation

Unlike typical projects that solely rely on pre-built libraries, this system includes a custom, manually implemented Support Vector Machine classifier. The custom implementation uses gradient descent optimization and supports three distinct loss functions to evaluate their impact on convergence and accuracy:

* Hinge Loss: The standard max-margin objective function for SVMs, penalizing predictions that fall within the margin.
* Squared Hinge Loss: A variation that applies a quadratic penalty to margin violations, often leading to smoother gradients and faster convergence in certain datasets.
* Logistic Loss: Implementing a logistic regression objective, transforming the margin-based approach into a probabilistic framework while maintaining the linear decision boundary.

The manual SVM includes configurable learning rates, L2 regularization (lambda parameter), and epoch controls. It streams its internal state at designated intervals, allowing the system to capture and plot the loss convergence curve over time.

## Data Processing Pipeline

The system processes the SMS Spam Collection Dataset through a robust pipeline designed for text analytics. The pipeline executes the following stages:

1. Data Ingestion: Fetches and loads the raw tab-separated text data.
2. Text Sanitization: Normalizes the text by converting it to lowercase and stripping all punctuation using regular expressions.
3. Vocabulary Construction: Computes term frequencies across the entire corpus and builds a focused vocabulary of the most significant tokens.
4. Vectorization: Transforms the raw text messages into a Bag-of-Words numerical matrix suitable for mathematical optimization.
5. Noise Injection: Introduces Gaussian noise to the feature matrix to simulate real-world variance and stress-test the model's robustness.
6. Dataset Splitting: Randomly partitions the vectorized data into discrete training and testing sets to ensure unbiased evaluation.

## Real-time Dashboard and Visualization

The web interface acts as a command center for the machine learning pipeline. When the training process is initiated, the backend spawns a generator that yields continuous updates. The frontend captures these events and populates a dedicated terminal window in the browser, displaying the live epoch progression and loss metrics. Upon completion, the system generates a dynamic convergence graph using Matplotlib, encodes it in Base64, and renders it directly in the dashboard alongside the final accuracy metrics for each loss function and the Scikit-Learn reference model.

## Live Classification Engine

Beyond the training visualization, the project includes a dedicated testing environment. A global model is instantiated and trained upon request, loading the optimized vocabulary and support vectors into memory. Users can input arbitrary text into the testing interface, which is immediately sanitized, vectorized, and evaluated against the trained global model to provide an instant Ham or Spam classification. 

## Tech Stack and Dependencies

* Backend Framework: Flask (Python)
* Machine Learning & Math: NumPy, Scikit-Learn
* Data Manipulation: Pandas
* Visualization: Matplotlib
* Frontend: HTML5, Vanilla CSS, JavaScript, Bootstrap 5

## Installation and Execution Guide

Ensure that Python 3.8 or higher is installed on your system. 

1. Clone the repository and navigate to the project directory.
2. Install the required Python packages using pip:
   pip install flask numpy pandas matplotlib scikit-learn
3. Execute the main application file:
   python app.py
4. The Flask development server will start on the default port. Access the application by opening a web browser and navigating to the local address provided in the terminal.

## Project Structure

* app.py: The main Flask application entry point, defining the routes, SSE streaming endpoint, and request handling.
* svm_model.py: The core machine learning module containing the data processing pipeline, the manual SVM class, the streaming analysis generator, and the global prediction logic.
* templates/index.html: The primary dashboard interface featuring the live training terminal, results table, and convergence chart.
* templates/test.html: The interactive interface for testing custom messages against the trained global model.
* static/bg.png: The high-resolution background asset utilized across the application views.

## Future Enhancements

The modular design of this system allows for significant future expansions. Planned enhancements include the integration of more advanced NLP techniques such as TF-IDF weighting and word embeddings, the implementation of cross-validation for hyperparameter tuning, and the expansion of the dashboard to support multi-class classification visualization.
