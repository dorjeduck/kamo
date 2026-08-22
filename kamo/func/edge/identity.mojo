from std.algorithm import vectorize

from kamo import MN, MM, MV, SD, SD2, simd_width
from . import EdgeFunc


struct Identity(EdgeFunc):
    var x_bounds: SD2
    var num_trainable_params: Int

    def __init__(
        out self, num_trainable_params: Int, x_bounds: SD2 = SD2(-1, 1)
    ):
        self.x_bounds = x_bounds
        self.num_trainable_params = num_trainable_params

    def bounds(self) -> SD2:
        return self.x_bounds

    def calc_phi_mat(self, phi_mat: MM, xx: MV, grad: Bool = False):
        if not grad:
            for i in range(self.num_trainable_params):
                phi_mat.insert_row(i, xx)
        else:

            def _one[width: Int](iv: Int) {imm phi_mat}:
                phi_mat._mat_ptr.unsafe_store[width=width](iv, 1.0)

            vectorize[simd_width](self.num_trainable_params * xx.size, _one)
