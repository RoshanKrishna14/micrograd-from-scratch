# Micrograd from Scratch

A minimal automatic differentiation engine and neural network library built from scratch using Python.

## About the Project

Micrograd from Scratch is an educational project focused on understanding the internal working of neural networks and automatic differentiation.

The main objective is to implement the fundamental components of a neural network from scratch and understand how mathematical operations, computational graphs, gradients, and backpropagation work together.

This project is inspired by Andrej Karpathy's Micrograd and his approach to learning neural networks through implementation.

## Features

- Scalar-based automatic differentiation
- Computational graph construction
- Backpropagation using the chain rule
- Gradient calculation
- Tanh activation function
- Neuron implementation
- Layer implementation
- Multi-Layer Perceptron (MLP)
- Neural network training using gradient descent
- Computational graph visualization

## Project Structure

```text
micrograd-from-scratch/
│
├── micrograd/
│   ├── __init__.py
│   ├── engine.py
│   └── nn.py
│
├── examples/
│   └── train_mlp.py
│
├── notebooks/
│   └── AK1/
│
├── tests/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Core Concepts

### 1. Automatic Differentiation

Automatic differentiation is a technique used to calculate derivatives by tracking mathematical operations and applying the chain rule.

### 2. Computational Graph

A computational graph represents mathematical operations as nodes connected through dependencies.

Each node stores its numerical value, references to its previous nodes, and the operation used to create it.

### 3. Forward Propagation

Forward propagation calculates the output by passing input values through mathematical operations and neural network layers.

### 4. Backpropagation

Backpropagation calculates gradients by applying the chain rule in reverse order through the computational graph.

These gradients help determine how each parameter contributes to the final output.

### 5. Neural Network Architecture

The neural network implementation consists of:

- **Neuron:** Performs weighted summation and applies an activation function.
- **Layer:** Groups multiple neurons together.
- **MLP:** Combines multiple layers to create a neural network.

## Technologies Used

- Python
- NumPy
- Jupyter Notebook
- Matplotlib
- Graphviz

## Installation

Clone the repository:

```bash
git clone https://github.com/RoshanKrishna14/micrograd-from-scratch.git
```

Navigate to the project directory:

```bash
cd micrograd-from-scratch
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run the MLP training example:

```bash
python examples/train_mlp.py
```

You can also explore the Jupyter notebooks to understand the implementation step by step.

## Learning Objectives

Through this project, I aim to develop a deeper understanding of:

- How automatic differentiation works internally.
- How computational graphs are constructed.
- How gradients are calculated using backpropagation.
- How the chain rule is applied in neural networks.
- How neurons and layers are implemented.
- How neural networks learn through gradient descent.

## Future Improvements

- Expand unit testing.
- Experiment with different activation functions.
- Implement additional optimization algorithms.
- Explore more complex neural network architectures.
- Improve computational graph visualization.

## Acknowledgements

Inspired by Andrej Karpathy's educational work on Micrograd.

Original reference: https://github.com/karpathy/micrograd

---

**Built as a hands-on learning project to understand the mathematics and implementation behind neural networks.**