#I should learn how to actually use pytest
from functions import FUNCTIONS
import numpy as np
from optimizer import Optimizer

def calcGradient(individualPartials: np.ndarray, differences: np.ndarray, numPoints: int):
    """
    Calculate the partial derivative of the mean squared error with respect to a given parameter a:
    2/n * sum over all points(
    (f(xi)-yi)
    (partial/partial a of activation function at the point))
    
    given:
    individualPartials (1d array of partial/partial a of the activation function for each point)
    differences (f(xi)-yi for each point)
    and numPoints (the length of each array)
    """
    sigma = np.sum(differences * individualPartials)
    return 2 / numPoints *sigma #loss function is dimensionless so the 2 is rather pointless

if __name__ == "__main__":
    polynomialCoeffs = np.array([[0, 0], [-5, 1], [0, 2]])
    PolynomialFunction = FUNCTIONS["Polynomial"]

    #2d array with [[xi],[yi]]
    points = np.array([[0, 1, 2, 4, 6], [0, 1, 2, 4, 6]])
    values = PolynomialFunction.applyFunction(polynomialCoeffs, points[0])

    invarianceArray = PolynomialFunction.constructInvarianceArray(polynomialCoeffs)

    #Array with the lambdae 
    derivFunctions = PolynomialFunction.constructDerivs(polynomialCoeffs, invarianceArray)


    """
    Need to calculate:
    2/n * sum over all points((f(xi)-yi)
    (partial derivative of loss function at the point with respect to the parameter in question))
    with respect to each parameter
    """
    #f(xi)-yi
    differences = values-points[1]

    #Make a parallel array to coeffs where each coeffecient gets replaced with an array 
    #to represent the partial derivative of the loss with respect to each point

    coeffsShape = (len(polynomialCoeffs), PolynomialFunction.getNumParameters(),)
    parameterGradients = np.zeros(
        shape=(coeffsShape[0], coeffsShape[1],), 
        dtype=np.float64
    )
    
    #Gotta go in a python loop :(
    for i in range(coeffsShape[0]):
        for j in range(coeffsShape[1]):
            
            #Calculate the derivative of the activation function
            parameterGradients[i, j] = calcGradient(
                derivFunctions[i, j](points[0]), #partial/partial a for each point
                differences, #f(xi) -yi for each point
                len(points[0]) #number of terms i
            )

    print(parameterGradients)

    optimizer = Optimizer(PolynomialFunction, points, 3, 0, 0)
    optimizer.funcCoeffs = polynomialCoeffs
    print(optimizer.calcGradients())

    print(polynomialCoeffs ** 2 - parameterGradients)


