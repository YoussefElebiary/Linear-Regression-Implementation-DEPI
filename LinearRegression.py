class LinearRegression:
    def __init__(
            self,
            learning_rate: float = 1e-3,
            epochs: int = 10000,
            nudge: float = 1e-5,
            method: str = "GD",
    ) -> None:
        # Intialize the variables
        self.w = []
        self.b = 0
        self.lr = learning_rate
        self.epochs = epochs
        self.nudge = nudge
        self.method = method
        self.is_fitted = False
    
    def fit(self, X: list[list[float]], y: list[float]) -> None:
        assert len(X) == len(y), f"Data size must be equal, X = {len(X)} and y = {len(y)}"

        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]
        # Intialize the parameters
        self.__init_parameters(len(X[0]))

        if self.method == "SIMPLE":  # Use Simple Trick
            for epoch in range(self.epochs):
                for idx in range(len(X)):
                    pred = self.predict([X[idx]])[0]
                    if (y[idx] > pred) and (X[idx][0] > 0):     # Case 1
                        self.w[0] += self.lr + self.nudge
                        self.b += self.lr + self.nudge
                    elif (y[idx] > pred) and (X[idx][0] <= 0):  # Case 2
                        self.w[0] -= self.lr + self.nudge
                        self.b += self.lr + self.nudge
                    elif (y[idx] < pred) and (X[idx][0] > 0):   # Case 3
                        self.w[0] -= self.lr + self.nudge
                        self.b -= self.lr + self.nudge
                    elif (y[idx] < pred) and (X[idx][0] <= 0):  # Case 4
                        self.w[0] += self.lr + self.nudge
                        self.b -= self.lr + self.nudge
        elif self.method == "SQUARE":  # Use Square Trick
            for epoch in range(self.epochs):
                for idx in range(len(X)):
                    pred = self.predict([X[idx]])[0]
                    self.w[0] += self.lr * X[idx][0] * (y[idx] - pred) + self.nudge
                    self.b += self.lr * (y[idx] - pred)
        elif self.method == "ABSOLUTE":  # Use Absolute Trick
            for epoch in range(self.epochs):
                for idx in range(len(X)):
                    pred = self.predict([X[idx]])[0]
                    if (y[idx] > pred):
                        self.w[0] += self.lr * X[idx][0] + self.nudge
                        self.b += self.lr + self.nudge
                    else:
                        self.w[0] -= self.lr * X[idx][0] + self.nudge
                        self.b -= self.lr + self.nudge
        elif self.method == "GD":  # Use Gradient Descent
            for epoch in range(self.epochs):
                for idx in range(len(X)):
                    y_hat: float = self.predict([X[idx]])[0]
                    for col in range(len(X[idx])):
                        grad: float = (y_hat - y[idx]) * X[idx][col]
                        self.w[col] -= self.lr * grad

                    self.b -= self.lr * (y_hat - y[idx])
        else:
            raise AttributeError(f"LinearRegression::fit()    -    Method ({self.method}) is not supported. Supported methods are ['SIMPLE', 'SQUARE', 'ABSOLUTE', 'GD'].")

        self.is_fitted = True

    def predict(self, X: list[list[float]]) -> list[float]:
        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]
        assert len(X[0]) == len(self.w), f"Invalid Parameter Size, X = {len(X[0])} and W = {len(self.w)}"

        results: list[float] = []

        for record in X:
            temp_result: float = self.b

            for weight, feature in zip(self.w, record):
                temp_result += weight * feature

            results.append(temp_result)
        
        return results

    def MSE(self, y_hat: list[float], y_true: list[float]) -> float:
        assert len(y_hat) == len(y_true), f"Data size must be equal, Predicitions = {len(y_hat)} and Ground Truth = {len(y_true)}"
        
        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]

        loss: float = 0.0

        for idx in range(len(y_hat)):
            loss += (y_hat[idx] - y_true[idx]) * (y_hat[idx] - y_true[idx])
        
        return loss / len(y_hat)
    
    def MAE(self, y_hat: list[float], y_true: list[float]) -> float:
        assert len(y_hat) == len(y_true), f"Data size must be equal, Predicitions = {len(y_hat)} and Ground Truth = {len(y_true)}"

        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]

        loss: float = 0.0

        for idx in range(len(y_hat)):
            loss += abs(y_hat[idx] - y_true[idx])
        
        return loss / len(y_hat)
    
    def R2(self, y_hat: list[float], y_true: list[float]) -> float:
        assert len(y_hat) == len(y_true), f"Data size must be equal, Predicitions = {len(y_hat)} and Ground Truth = {len(y_true)}"

        mean: float = sum(y_true) / len(y_true)
        RSS: float = self.MSE(y_hat, y_true) * len(y_hat)
        TSS: float = self.MSE(y_true, [mean] * len(y_true)) * len(y_true)

        return 1 - (RSS / TSS) if TSS else 0.0

    def _init_parameters(self, dim: int = -1) -> None:
        assert dim != -1, "Error while intializing the parameters, dim = -1"
        from random import random
        self.w = []
        for _ in range(dim):
            self.w.append(random())
        self.b = random()



class LogisticRegression(LinearRegression):
    def __init__(
            self,
            learning_rate: float = 1e-3,
            epochs: int = 10000,
            threshold: float = 0.5,
    ) -> None:
        super().__init__(learning_rate, epochs, 0.0)
        self.threshold = threshold
        self.is_fitted = False

    def fit(self, X: list[list[float]], y: list[float]) -> None:
        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]

        super()._init_parameters(len(X[0]))

        for epoch in range(self.epochs):
            for idx in range(len(X)):
                y_hat = self.b + sum(w * f for w, f in zip(self.w, X[idx]))
                y_hat = self.__sigmoid(y_hat)

                for col in range(len(X[idx])):
                    self.w[col] -= self.lr * (y_hat - y[idx]) * X[idx][col]
                
                self.b -= self.lr * (y_hat - y[idx])

        self.is_fitted = True

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        if isinstance(X[0], (int, float, np.floating)):
            X = [[x] for x in X]
            
        res = super().predict(X)

        return self.__sigmoid(res)
    
    def predict(self, X: list[list[float]]) -> list[float]:
        proba = self.predict_proba(X)
        return [1 if p > self.threshold else 0 for p in proba]

    def __sigmoid(self, X):
        if isinstance(X, (int, float, np.floating)):
            return 1 / (1 + np.exp(-X))
        else:
            return [1 / (1 + np.exp(-x)) for x in X]
    
    def accuracy(self, y_hat, y) -> float:
        y_hat = [y_hat] if isinstance(y_hat, (int, float, np.floating)) else list(y_hat)
        y = [y] if isinstance(y, (int, float, np.floating)) else list(y)

        correct = 0
        for a, b in zip(y_hat, y):
            correct += a == b

        return correct / len(y)
    
    def precision(self, y_hat, y) -> float:
        y_hat = [y_hat] if isinstance(y_hat, (int, float, np.floating)) else list(y_hat)
        y = [y] if isinstance(y, (int, float, np.floating)) else list(y)

        TP = sum([1 if a == 1 and b == 1 else 0 for a, b in zip(y_hat, y)])
        FP = sum([1 if a == 1 and b == 0 else 0 for a, b in zip(y_hat, y)])

        return TP / (TP + FP) if TP + FP > 0 else 0.0
    
    def recall(self, y_hat, y) -> float:
        y_hat = [y_hat] if isinstance(y_hat, (int, float, np.floating)) else list(y_hat)
        y = [y] if isinstance(y, (int, float, np.floating)) else list(y)

        TP = sum([1 if a == 1 and b == 1 else 0 for a, b in zip(y_hat, y)])
        FN = sum([1 if a == 0 and b == 1 else 0 for a, b in zip(y_hat, y)])

        return TP / (TP + FN) if TP + FN > 0 else 0.0
    
    def f1(self, y_hat, y) -> float:
        p = self.precision(y_hat, y)
        r = self.recall(y_hat, y)

        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    def MSE(self, *args, **kwargs):
        raise NotImplementedError("MSE is not supported for LogisticRegression")

    def MAE(self, *args, **kwargs):
        raise NotImplementedError("MAE is not supported for LogisticRegression")

    def R2(self, *args, **kwargs):
        raise NotImplementedError("R² is not supported for LogisticRegression")



import numpy as np
np.random.seed(42)
###########################
#    LINEAR REGRESSION    #
###########################
# x1 = np.random.uniform(0, 10, 1000)
# # x2 = np.random.uniform(0, 10, 1000)
# noise = np.random.normal(0, 0.3, size=1000)

# # y = 3 * x1 - 2 * x2 + 5 + noise
# y = 3 * x1 + 5 + noise

# # X = np.column_stack((x1, x2))
# X = x1

# lr = LinearRegression(0.001, 20_000, 0.0, method='GD')
# lr.fit(X, y)
# print(f"Finished training for {lr.epochs} epochs")
# print("Weights =", lr.w)
# print("Bias =", lr.b)

# print()
# # print(f"\nPrediction for x1 = {10.0} and x2 = {11.0} is", lr.predict([[10.0, 11.0]])[0])
# print(f"\nPrediction for x1 = {10.0} is", lr.predict([[10.0]])[0])
# # print(f"Expected value is", 3 * 10.0 - 2 * 11.0 + 5)
# print(f"Expected value is", 3 * 10.0 + 5)

# print()
# print("Train Data Evaluation:")
# train_pred = lr.predict(X)
# print("MSE  =", f"{lr.MSE(train_pred, y):.4f}")
# print("RMSE =", f"{np.sqrt(lr.MSE(train_pred, y)):.4f}")
# print("MAE  =", f"{lr.MAE(train_pred, y):.4f}")
# print("R2   =", f"{lr.R2(train_pred, y):.4f}")



#############################
#    LOGISTIC REGRESSION    #
#############################
x1 = np.random.uniform(0, 10, 1000)

noise = np.random.normal(0, 1, size=1000)
linear_part = 3 * x1 + 5 + noise
y = (linear_part > 20).astype(int)

X = [[val] for val in x1]

log_reg = LogisticRegression(learning_rate=0.001, epochs=20_000, threshold=0.5)
log_reg.fit(X, y)

print(f"Finished training for {log_reg.epochs} epochs")
print("Weights =", log_reg.w)
print("Bias =", log_reg.b)

print("\nPrediction test:")
test_x = [[2.0], [5.0], [8.0]]
print("Probabilities:", log_reg.predict_proba(test_x))
print("Predicted classes:", log_reg.predict(test_x))

print("\nTrain Data Evaluation:")
train_pred = log_reg.predict(X)
print("Accuracy  =", f"{log_reg.accuracy(train_pred, y):.4f}")
print("Precision =", f"{log_reg.precision(train_pred, y):.4f}")
print("Recall    =", f"{log_reg.recall(train_pred, y):.4f}")
print("F1 Score  =", f"{log_reg.f1(train_pred, y):.4f}")