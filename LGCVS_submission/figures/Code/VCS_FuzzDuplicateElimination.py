from pymoo.core.duplicate import ElementwiseDuplicateElimination
# from pymoo.model.duplicate import ElementwiseDuplicateElimination
# from pymoo.core.individual.Individual
import numpy as np
class FuzzDuplicateElimination(ElementwiseDuplicateElimination):
    def __init__(self, th=0.1):
        super().__init__()
        self.Th = self.getThresholdArray()  # 阈值
        self.th = th
    def is_equal(self, a, b):
        for i in range(12):
            # if (abs(a.X.X[i] - b.X.X[i]) > self.Th[i]):
            if (abs(a.X[i] - b.X[i]) > self.Th[i]):
                return False
        return True
    def unchangeChecker(self, a,b):
        counter = 0
        # print(type(x))
        lower_bound = [4200, 0.1, 1.0, 0.2, 0.3, 8.0, 1940, 0.2, 1.0, 0.2, 31.7, 1200]
        upper_bound = [5900, 0.2, 3.0, 0.4, 0.6, 12.0, 2700, 0.5, 3.0, 0.3, 36.0, 1600]
        default_x = [5800, 0.15, 2, 0.35, 0.5, 10, 2404, 0.3, 3.5, 0.25, 35.5, 1500]
        Th = []
        for i in range(12):
            beta = 0
            Di = (upper_bound[i]-lower_bound[i])
            if(Di>1000):
                beta = 0.01
            elif Di>=100:
                beta = 0.02
            elif Di>=1:
                beta = 0.04
            else:
                beta = 0.08
            Th.append(Di * beta)

        configA = a.X
        configB = b.X
        for i in range(12):
            if(abs(a.X[i]-b.X[i])>Th[i]):
                return True
        # print(Th)


        return False
    def getThresholdArray(self):
        lower_bound = [4200, 0.1, 1.0, 0.2, 0.3, 8.0, 1940, 0.2, 1.0, 0.2, 31.7, 1200]
        upper_bound = [5900, 0.2, 3.0, 0.4, 0.6, 12.0, 2700, 0.5, 3.0, 0.3, 36.0, 1600]
        default_x = [5800, 0.15, 2, 0.35, 0.5, 10, 2404, 0.3, 3.5, 0.25, 35.5, 1500]
        Th = []
        for i in range(12):
            beta = 0
            Di = (upper_bound[i] - lower_bound[i])
            if (Di > 1000):
                beta = 0.01
            elif Di >= 100:
                beta = 0.02
            elif Di >= 1:
                beta = 0.04
            else:
                beta = 0.08
            Th.append(Di * beta)
        return Th

def to_float(val):
    if isinstance(val, bool) or isinstance(val, np.bool_):
        return 0.0 if val else 1.0
    else:
        return val