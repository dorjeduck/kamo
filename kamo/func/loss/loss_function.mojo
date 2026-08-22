from kamo import MN, MM, MV, SD, SD2


trait LossFunction(Copyable, Movable, Deinitable):
    def __init__(out self, n_in: Int):
        ...

    def __call__(mut self, y: MV, y_train: MV) -> SD:
        ...

    def get_loss(self) -> SD:
        ...

    def get_dloss_dy(self) -> MV:
        ...

    def calc_loss(mut self):
        ...

    def calc_dloss_dy(mut self):
        ...
