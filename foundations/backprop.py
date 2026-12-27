import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)

        # dL/dW = dL/dy_hat * dy_hat/dW
        
        # do forward pass to get value
        # get the dL_dw

        z = np.dot(x, w) + b
        y_hat = 1 / (1 + np.exp(-z))
        dL_dy_hat = (y_hat - y_true)
        dy_hat_dW = y_hat*(1-y_hat)*x
        dy_hat_db = y_hat*(1-y_hat)
        dL_dW = dL_dy_hat * dy_hat_dW
        dL_db = dL_dy_hat * dy_hat_db
        return np.round(dL_dW,5), np.round(dL_db,5)


        
