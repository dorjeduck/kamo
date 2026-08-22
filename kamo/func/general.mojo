from std.algorithm import vectorize

from kamo import MN, MM, MV, SD, SD2, dtype, simd_width

comptime ACF = def (SD, Bool) thin -> SD
comptime ACF_MV = def (MV, Bool) thin -> MV


def identity(x: SD, grad: Bool = False) -> SD:
    if not grad:
        return x
    else:
        return 1.0


def silu(x: SD, grad: Bool = False) -> SD:
    if not grad:
        return x / (1.0 + MN.exp(-x))
    else:
        return (1.0 + MN.exp(-x) + x * MN.exp(-x)) / MN.pow(1.0 + MN.exp(-x))


def relu(x: SD, grad: Bool = False) -> SD:
    var res: SD = 0.0
    if not grad:
        return res if x < 0 else x
    else:
        return res if x < 0 else 1.0


def tanh_act(x: SD, grad: Bool = False) -> SD:
    if not grad:
        return MN.tanh(x)
    return 1 - MN.tanh(x) ** 2


def sigmoid_act(x: SD, grad: Bool = False) -> SD:
    if not grad:
        return 1 / (1 + MN.exp(-x))
    return sigmoid_act(x, False) * (1 - sigmoid_act(x, False))


def identity_mv(x: MV, grad: Bool = False) -> MV:
    if not grad:
        return x.copy()
    else:
        return MV(x.size, 1.0)


def silu_mv(x: MV, grad: Bool = False) -> MV:
    if not grad:
        return x / (1.0 + MN.exp(-x))
    else:
        var sigmoid_x = MV(x.size, 1.0) / (SD(1.0) + MN.exp(-x))
        return sigmoid_x * (1.0 + x * (1.0 - sigmoid_x))


def relu_mv(x: MV, grad: Bool = False) -> MV:
    var res = MV(x.size)
    if not grad:

        def _relu[width: Int](iv: Int) {imm x, imm res}:
            var xv = x.load[width=width](iv)
            var mask = xv.gt(SIMD[dtype, width](0))
            res.store[width=width](
                iv, mask.select(xv, SIMD[dtype, width](0))
            )

        vectorize[simd_width](x.size, _relu)

    else:

        def _relu_grad[width: Int](iv: Int) {imm x, imm res}:
            var mask = x.load[width=width](iv).gt(SIMD[dtype, width](0))
            res.store[width=width](
                iv, mask.select(SIMD[dtype, width](1), SIMD[dtype, width](0))
            )

        vectorize[simd_width](x.size, _relu_grad)

    return res^


def tanh_act_mv(x: MV, grad: Bool = False) -> MV:
    if not grad:
        return MN.tanh(x)
    return 1 - MN.tanh(x) ** 2


def sigmoid_act_mv(x: MV, grad: Bool = False) -> MV:
    if not grad:
        return MN.pow(1 + MN.exp(-x), -1)
    return sigmoid_act_mv(x, False) * (1 - sigmoid_act_mv(x, False))
