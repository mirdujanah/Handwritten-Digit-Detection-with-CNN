# Code Explanation: Handwritten Digit Detection with CNN

This note explains the main steps and code blocks in `main.py` for students learning about CNNs and digit recognition.

---

## 1. Importing Libraries
```python
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
```
- **tensorflow**: For building and training the neural network.
- **numpy**: For numerical operations and array handling.
- **matplotlib**: For visualizing images and results.

## 2. Loading the MNIST Dataset
```python
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]
    return (x_train, y_train), (x_test, y_test)
```
- Loads handwritten digit images and labels.
- Normalizes pixel values to [0, 1].
- Adds a channel dimension for CNN input.

## 3. Building the CNN Model
```python
def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
```
- **Conv2D**: Extracts features from images.
- **MaxPooling2D**: Reduces spatial size, keeps important features.
- **Flatten**: Converts 2D data to 1D.
- **Dense**: Fully connected layers for classification.
- **softmax**: Outputs probabilities for each digit (0-9).

## 4. Training and Evaluating the Model
```python
def train_and_evaluate():
    (x_train, y_train), (x_test, y_test) = load_data()
    model = build_model()
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f'\nTest accuracy: {test_acc}')
    model.save('mnist_cnn.h5')
    return model, (x_test, y_test)
```
- Trains the model for 5 epochs.
- Evaluates accuracy on test data.
- Saves the trained model.

## 5. Making Predictions
```python
def predict_sample(model, x_test, y_test, idx=0):
    img = x_test[idx]
    plt.imshow(img.squeeze(), cmap='gray')
    plt.title('True label: {}'.format(y_test[idx]))
    plt.show()
    pred = np.argmax(model.predict(img[np.newaxis, ...]))
    print(f'Predicted label: {pred}')
```
- Shows a test image and its true label.
- Predicts the digit using the trained model.
- Prints the predicted label.

## 6. Main Execution
```python
if __name__ == "__main__":
    model, (x_test, y_test) = train_and_evaluate()
    predict_sample(model, x_test, y_test, idx=0)
```
- Trains and evaluates the model, then predicts a digit from the test set.
