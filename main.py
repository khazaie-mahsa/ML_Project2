import numpy as np

class LogisticRegression:
    def __init__(self, x,y):
        self.x_train = x
        self.y_train = y
        self.weights = np.random.rand(x.shape[1])
        print(self.weights)

    def logistic_regression(self):
        #given x and y are vectors, we need to compute w.x
        # weights=np.random.rand(len(x_data)+1)
        gradient = self.y_train * np.dot(self.x_train, self.weights)
        gradient =  np.sum(np.dot(self.y_train, self.x_train))/ np.sum((1 + np.exp(gradient)))
        return gradient

    def update_weights(self, lr, gradient):
        # denominator = 1 + (self.y_train * np.exp(np.dot(self.x_train, self.weights)))
        # numerator = np.dot(self.x_train, self.weights)
        batch_gds = np.mean(gradient)
        self.weights = self.weights + lr * batch_gds

    def train_loop(self, epochs, lr):
        for i in range(epochs):
            gradient = self.logistic_regression()
            self.update_weights(lr, gradient)
        print(self.weights)

    def predict(self, x):
        logit = self.weights * x
        return 1 / (1 + np.exp(-logit))


if __name__ == '__main__':
    x_train = np.linspace(1, 8, 8)
    print(x_train)
    x_train_reshaped = np.column_stack((np.ones(len(x_train)), x_train))
    y_train = np.array([-1,1,-1,1,-1,1,1,1])
    LR = LogisticRegression(x_train_reshaped,y_train)
    LR.train_loop(50,0.0001)

    # train_err=0
    eval = LR.predict(x_train_reshaped)
    print(eval)
    eval[eval > 0.5] = 1
    eval[eval <= 0.5] = -1
    print(eval)
    train_err = np.where(eval[:,1] != y_train)
    print(f"error rate{len(train_err)/len(y_train)}")

    x_test = [2,0,3,1,2,0]
    x_test = np.column_stack((np.ones(len(x_test)), x_test))
    print(f"test data:\n {x_test}")
    pred = LR.predict(x_test)
    print(pred)
    pred[pred > 0.5] = 1
    pred[pred <= 0.5] = -1
    print(pred)