from kamo import MN, MM, MV, SD, SD2
from . import LossFunction


struct SquaredLoss(LossFunction):
    var n_in: Int
    var y: MV
    var dloss_dy: MV
    var loss: SD
    var y_train: MV

    def __init__(out self, n_in: Int):
        self.n_in = n_in

        self.y = MV(0)
        self.dloss_dy = MV(0)
        self.loss = 0
        self.y_train = MV(0)

    def __call__(mut self, y: MV, y_train: MV) -> SD:
        self.y = y.copy()
        self.y_train = y_train.copy()
        self.calc_loss()
        self.calc_dloss_dy()

        return self.loss

    def get_loss(self) -> SD:
        return self.loss

    def get_dloss_dy(self) -> MV:
        return self.dloss_dy.copy()

    def calc_loss(mut self):
        self.loss = MN.mean(self.y - self.y_train)

    def calc_dloss_dy(mut self):
        self.dloss_dy = 2 * (self.y - self.y_train) / SD(self.y.size)
