from kamo import MN, MM, MV, SD, SD2


trait EdgeFunc(Copyable, Deinitable, Movable):
    def __init__(
        out self, num_trainable_params: Int, x_bounds: SD2 = SD2(-1, 1)
    ):
        ...

    def bounds(self) -> SD2:
        """The input interval this edge function was built for."""
        ...

    def calc_phi_mat(self, phi_mat: MM, x: MV, grad: Bool = False):
        ...

    def scale_to_unit(self, x: MV) -> MV:
        """Scale x from its own bounds to the unit interval [-1, 1]."""
        var b = self.bounds()
        return 2.0 * (x - b[0]) / (b[1] - b[0]) - 1.0
