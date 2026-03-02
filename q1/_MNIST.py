#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import matplotlib.pyplot as plt
import h5py



def load_data():

    with h5py.File("mnist_traindata (1).hdf5", "r") as f:
        X_train = f["xdata"][:]
        y_train = f["ydata"][:]

    with h5py.File("mnist_testdata (1).hdf5", "r") as f:
        X_test = f["xdata"][:]
        y_test = f["ydata"][:]




    y_train = np.argmax(y_train, axis=1)
    y_test = np.argmax(y_test, axis=1)


    y_train = (y_train == 2).astype(int)
    y_test = (y_test == 2).astype(int)


    X_train = X_train / 255.0
    X_test = X_test / 255.0

    return X_train, y_train, X_test, y_test



def sigmoid(z):
    return 1 / (1 + np.exp(-z))



def compute_loss(X, y, w, b, reg_lambda=0.0):

    z = X @ w + b
    p = sigmoid(z)

    eps = 1e-12
    loss = -np.mean(y*np.log(p+eps) + (1-y)*np.log(1-p+eps))


    loss += reg_lambda * np.sum(w**2)

    return loss



def compute_gradient(X, y, w, b, reg_lambda=0.0):

    N = len(y)

    z = X @ w + b
    p = sigmoid(z)

    error = p - y

    dw = (X.T @ error) / N
    db = np.mean(error)

    dw += 2 * reg_lambda * w

    return dw, db


def compute_accuracy(X, y, w, b):

    z = X @ w + b
    p = sigmoid(z)
    preds = (p >= 0.5).astype(int)

    return np.mean(preds == y)


def train(X_train, y_train, X_test, y_test,
          lr=0.05,
          iterations=1500,
          reg_lambda=1e-3):

    N, D = X_train.shape
    w = np.zeros(D)
    b = 0.0

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    for i in range(iterations):

        dw, db = compute_gradient(X_train, y_train, w, b, reg_lambda)

        w -= lr * dw
        b -= lr * db

        train_loss = compute_loss(X_train, y_train, w, b, reg_lambda)
        test_loss = compute_loss(X_test, y_test, w, b, reg_lambda)

        train_acc = compute_accuracy(X_train, y_train, w, b)
        test_acc = compute_accuracy(X_test, y_test, w, b)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)



    return w, b, train_losses, test_losses, train_accs, test_accs



if __name__ == "__main__":

    X_train, y_train, X_test, y_test = load_data()

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    w, b, train_losses, test_losses, train_accs, test_accs = train(
        X_train, y_train,
        X_test, y_test,
        lr=0.05,
        iterations=800,
        reg_lambda=1e-3
    )

    print("\nFinal Results:")
    print("Train Loss:", train_losses[-1])
    print("Test Loss:", test_losses[-1])
    print("Train Accuracy:", train_accs[-1])
    print("Test Accuracy:", test_accs[-1])


    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.legend()
    plt.xlabel("Iteration")
    plt.ylabel("Log Loss")
    plt.title("Loss vs Iteration")
    plt.show()


    plt.figure()
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(test_accs, label="Test Accuracy")
    plt.legend()
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Iteration")
    plt.show()


    with h5py.File("weights.h5", "w") as hf:
        hf.create_dataset("w", data=np.asarray(w))
        hf.create_dataset("b", data=np.asarray(b))

    print("Weights saved as weights.h5")


# In[ ]:




