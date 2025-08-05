import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]
    return (x_train, y_train), (x_test, y_test)

# Build CNN model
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

# Train and evaluate
def train_and_evaluate():
    (x_train, y_train), (x_test, y_test) = load_data()
    model = build_model()
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f'\nTest accuracy: {test_acc}')
    model.save('mnist_cnn.h5')
    return model, (x_test, y_test)

# Predict a digit from test set
def predict_sample(model, x_test, y_test, idx=0):
    img = x_test[idx]
    plt.imshow(img.squeeze(), cmap='gray')
    plt.title('True label: {}'.format(y_test[idx]))
    plt.show()
    pred = np.argmax(model.predict(img[np.newaxis, ...]))
    print(f'Predicted label: {pred}')

if __name__ == "__main__":
    model, (x_test, y_test) = train_and_evaluate()
    predict_sample(model, x_test, y_test, idx=0)
