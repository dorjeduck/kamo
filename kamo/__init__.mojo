from std.sys.info import simd_width_of


# settings
comptime dtype = DType.float32
comptime simd_width = 2 * simd_width_of[dtype]()
comptime eps = 1e-12

# convenience ...
from kamo.libs.monum import MoNum, MoVector, MoMatrix

comptime SD = Scalar[dtype]


@fieldwise_init
struct Bounds(ImplicitlyCopyable, Movable, Writable):
    """An inclusive `[lo, hi]` interval.

    Used both as a runtime value and as a struct parameter, so it must be
    `ImplicitlyCopyable`: a comptime `InlineArray` cannot be materialised to
    runtime.
    """

    var lo: SD
    var hi: SD

    def __getitem__(self, i: Int) -> SD:
        return self.lo if i == 0 else self.hi

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[", self.lo, ", ", self.hi, "]")


comptime SD2 = Bounds
comptime MN = MoNum[dtype, simd_width]
comptime MV = MoVector[dtype, simd_width]
comptime MM = MoMatrix[dtype, simd_width]
