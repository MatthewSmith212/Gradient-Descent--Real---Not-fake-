from functions import FunctionData
import numpy as np

class Optimizer:
    """
    This takes a function class, a data set and a learning rate
    and optimizes a function of that class 
    against that data set 
    """

    def generateCoefficients(self, coeffShape: tuple) -> np.ndarray:
        """
        This is just a stub. 
        If I find it advantageous to generate starting coefficients
        according to a probability distribution,
        I'll add that here
        """
        return np.zeros(shape=coeffShape, dtype=np.float64)

    def __init__(self, function: FunctionData, points: np.ndarray, numTerms: int, learningRate: float, beta: float):
        #record the external data. The function definition and the data to optimize against.
        self.function = function
        self.points = points

        #define the shape of all arrays relating to coefficients
        self.coeffShape = (numTerms, function.getNumParameters(),)
        self.funcCoeffs = self.generateCoefficients(self.coeffShape)

        #Track average gradients so that parameters adjust at the same rate
        self.velocity = np.ones(shape=self.coeffShape, dtype=np.float64)

        #data that doesn't change
        self.invarianceArray = function.constructInvarianceArray(self.funcCoeffs)

        #some constants
        self.LEARNINGRATE = np.float64(learningRate)
        self.BETA = np.float64(beta)


    def calcGradient(self, individualPartials: np.ndarray, differences: np.ndarray, numPoints: int):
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

    def calcGradients(self) -> np.ndarray:
        """
        Need to calculate:
        2/n * sum over all points((f(xi)-yi)
        (partial derivative of loss function at the point with respect to the parameter in question))
        with respect to each parameter.
        """
        """
        derivFunctions needs to be recalculated every pass 
        for all function types except polynomial.
        It'd be faster to make optimizer skip this for polynomials
        but it'd make the code uglier
        """
        derivFunctions = self.function.constructDerivs(self.funcCoeffs, self.invarianceArray)

        #The current function's output for each x-value 
        outputs = self.function.applyFunction(self.funcCoeffs, self.points[0])
        
        #f(xi)-yi
        differences = outputs-self.points[1]

        #Make a parallel array to coeffs where each value represents
        #the partial derivative of the loss with respect to that parameter
        parameterGradients = np.zeros(shape=self.coeffShape, dtype=np.float64)

        #Gotta go in a python loop :(
        for i in range(self.coeffShape[0]):
            for j in range(self.coeffShape[1]):
                
                #Calculate the derivative of the activation function
                parameterGradients[i, j] = self.calcGradient(
                    derivFunctions[i, j](self.points[0]), #partial/partial a for each point
                    differences, #f(xi) -yi for each point
                    len(self.points[0]) #number of terms i
                )

        return parameterGradients

    def updateVelocity(self, parameterGradients: np.ndarray, firstPass: bool):
        """
        Update the velocity which is ~= the average gradient.
        Beta is a "momentum factor" which keeps it from changing too drastically
        This is called RMSProp, apparently
        """
        if firstPass:
            #on the first pass there's no baseline so just take the gradient (squared), without the momentum
            self.velocity = parameterGradients ** 2
        else:
            self.velocity =  self.velocity * self.BETA - (1- self.BETA) * (parameterGradients ** 2)

