from kamo import MN, MM, MV, SD, SD2
from . import EdgeFunc


@fieldwise_init
struct ChebyshevPolynomial(EdgeFunc):
    var x_bounds: SD2
    var num_trainable_params: Int

    def __init__(
        out self, num_trainable_params: Int, x_bounds: SD2 = SD2(-1, 1)
    ):
        self.x_bounds = x_bounds
        self.num_trainable_params = num_trainable_params

    def scale_to_unit(self, x: MV) -> MV:
        """Scale x to the unit interval [-1, 1]."""
        return (
            2.0 * (x - self.x_bounds[0]) / (self.x_bounds[1] - self.x_bounds[0])
            - 1.0
        )

    def calc_phi_mat(self, phi_mat: MM, x: MV, grad: Bool = False):
        if not grad:
            for i in range(self.num_trainable_params):
                var c = self.chebyshev_polynomial(x, i)
                phi_mat.insert_row(i, c)
        else:
            for i in range(self.num_trainable_params):
                var c = self.chebyshev_polynomial_derivative(x, i)
                phi_mat.insert_row(i, c)

    def chebyshev_polynomial(self, x: MV, n: Int) -> MV:
        if n == 0:
            return MV(x.size, 1.0)
        elif n == 1:
            return x.copy()
        else:
            var xx = self.scale_to_unit(x)
            var vec_minus_two = MV(xx.size, 1.0)
            var vec_minus_one = xx.copy()
            var res: MV = MV(xx.size)
            for _ in range(2, n + 1):
                res = 2 * xx * vec_minus_one - vec_minus_two
                vec_minus_two = vec_minus_one.copy()
                vec_minus_one = res.copy()
            return res^

    def chebyshev_polynomial_derivative(self, x: MV, n: Int) -> MV:
        if n == 0:
            return MV(x.size)
        elif n == 1:
            return MV(x.size, 1.0)
        else:
            var vec_minus_two = MV(x.size, 1.0)
            var vec_minus_one = x.copy()

            var vec_prime_minus_two = MV(x.size)
            var vec_prime_minus_one = MV(x.size, 1.0)

            var res: MV
            var res_prime = MV(x.size)

            for _ in range(2, n + 1):
                res = 2 * x * vec_minus_one - vec_minus_two
                res_prime = (
                    2 * vec_minus_one
                    + 2 * x * vec_prime_minus_one
                    - vec_prime_minus_two
                )
                vec_minus_two = vec_minus_one.copy()
                vec_minus_one = res.copy()
                vec_prime_minus_two = vec_prime_minus_one.copy()
                vec_prime_minus_one = res_prime.copy()
            return res_prime^
