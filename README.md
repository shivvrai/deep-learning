# 🧠 Deep Learning & NLP Implementations

A comprehensive suite of practical deep learning, neural network architecture design, and natural language processing (NLP) experiments implemented in **PyTorch** and **TensorFlow / Keras**.

## 🛠️ Technology Stack
- **Frameworks:** PyTorch, TensorFlow 2.x, Keras
- **NLP & Visualization:** NLTK, WordCloud, Plotly, Seaborn, Matplotlib, Scikit-Learn
- **Data Manipulation:** NumPy, Pandas

## 📓 Notebook Directory & Architecture Overview

### 1. Fundamental Tensors & PyTorch Basics (`tensors_in_pytorch.ipynb`)
- Deep dive into PyTorch Tensor creation (`zeros`, `ones`, `rand`, `linspace`, `eye`), data type casting, and device management (CPU vs. CUDA/GPU hardware acceleration).
- Comprehensive demonstrations of scalar, element-wise, and multidimensional reduction math operations.

### 2. Convolutional Neural Networks for Computer Vision (`cnn.ipynb`, `cnn_mnist.ipynb`)
- **Architectures:** Multi-layer Conv2D + MaxPool feature extractors coupled with dense classification heads.
- **Datasets Tested:** CIFAR-10, Fashion-MNIST, and handwritten digit MNIST.
- **Evaluation:** Features model evaluation utilities, validation splitting, loss curve visualization, and full Scikit-Learn **Confusion Matrix** plotting for error diagnosis.

### 3. Recurrent Neural Networks & Sentiment Classifier (`RNN.ipynb`)
- Sequence modeling utilizing simple RNN and Spatial Dropout layers on the **IMDB Movie Reviews Dataset** (10,000 top vocabulary features).
- Includes vocabulary indexing helpers to dynamically decode integer sequences back into human-readable raw movie review texts.

### 4. Natural Language Processing Fundamentals (`NLP_basics.ipynb`)
- End-to-end sentiment and spam text classification workflow on the SMS Spam Corpus (`spam.csv`).
- Features tokenization, punctuation filtering, NLTK stopwords filtering, word frequency histograms, and aesthetic visual word clouds (`WordCloud`).
- Employs **Plotly Interactive Graphs** to visualize length distribution differentials between spam and ham messaging.

## 🚀 Setup & Execution
1. **Clone the repository:**
   ```bash
   git clone https://github.com/shivvrai/deep-learning.git
   cd deep-learning
   ```
2. **Install core dependencies:**
   ```bash
   pip install torch torchvision tensorflow nltk plotly seaborn scikit-learn pandas wordcloud
   ```
3. **Launch Jupyter:**
   ```bash
   jupyter notebook
   ```
   *Alternatively, all notebooks come pre-configured with Google Colab buttons for one-click browser execution.*
