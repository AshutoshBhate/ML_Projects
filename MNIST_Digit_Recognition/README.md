# MNIST Digit Recognition

This project is a simple machine learning model built using TensorFlow and Keras to classify handwritten digits from the MNIST dataset. It walks through loading the data, preprocessing it, building a neural network model, training it, and evaluating its performance.

##  Project Structure

- `MNIST_Digit_Recognition.ipynb`: Jupyter Notebook containing the complete workflow for digit recognition using the MNIST dataset.
- Uses TensorFlow and Keras for model building and training.

##  Features

- Loads and visualizes the MNIST dataset
- Preprocesses image data (normalization)
- Builds a fully connected neural network (Dense layers)
- Trains the model and evaluates its performance
- Visualizes predictions on test samples

##  Model Architecture

Each 28x28 image is flattened into 784 pixel values. The notebook trains two networks on them, for 5 epochs each:

1. **No hidden layer:** One Dense output layer with 10 neurons (one per digit), Sigmoid activation
2. **One hidden layer:** A Dense layer with 100 neurons, ReLU activation, and the same output layer

The last cells build the second network again with a Keras `Flatten` layer, so the images don't have to be flattened by hand.

##  Accuracy

| Model | Training accuracy | Test accuracy |
| ----- | ----------------- | ------------- |
| No hidden layer | 92.66% | 92.52% |
| One hidden layer (100 neurons) | 98.48% | **97.85%** |

##  Requirements

Make sure to install the following Python packages:

```bash
pip install tensorflow numpy matplotlib seaborn
```

## Usage

### Clone the repository:

```
git clone https://github.com/AshutoshBhate/ML_Projects.git
cd ML_Projects/MNIST_Digit_Recognition
```

### Open the notebook:

```
jupyter notebook MNIST_Digit_Recognition.ipynb
```

### Run the cells in sequence to train and test the model.

## Notes
- The model can be further improved using CNNs for better accuracy on image data.
- Currently uses a fully connected architecture suitable for beginners.
