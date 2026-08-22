from kamo import MN, MM, MV, SD, SD2
from kamo.func import identity, relu, ACF
from kamo.neuron import NeuronType, NeuronID

# Small positive initial bias. With non-negative inputs and ReLU, a zero bias
# lets a neuron start permanently blocked: it never fires, so its derivative is
# zero and no gradient ever reaches it. A positive offset keeps every neuron
# alive at iteration 0 regardless of how the weights were drawn.
comptime INIT_BIAS: SD = 0.01


@fieldwise_init
struct NeuronNN[ACTIVATION_FUNC: ACF = relu](NeuronType):
    var n_in: Int  # number edges
    var xin: MV  # edges input
    var xmid: MV  # edges output, neuron input
    var weights: MM  # neuron weights
    var bias: SD  # neuron bias
    var xout: SD  # neuron output

    var dxout_dxmid: MV  # derivative d xout / d xmid:
    var dxout_dbias: SD  # derivative d xout / d bias
    var dxmid_dw: MM  # derivative d xmid / d w: (n_in, n_weights_per_edge)
    var dxmid_dxin: MV  # derivative d xmid / d xin
    var dxout_dxin: MV  # (composite) derivative d xout / d xin
    var dxout_dw: MM  # (composite) derivative d xout / d w
    var dloss_dw: MM  # (composite) derivative d loss / d w
    var dloss_dbias: SD  # (composite) derivative d loss / d bias

    var activation_input: SD
    var activation: ACF  # identity on the output neuron, ACTIVATION_FUNC otherwise

    var unit_vec: MV

    var id: NeuronID

    def __init__(
        out self,
        id: NeuronID,
        n_in: Int,
        num_trainable_edge_params: Int,  # always 1 for NeuronNN
        weights_range: SD2,
        calc_phi_mat: Bool = True,  # not used by NN
        linear_output: Bool = False,
    ):
        self.id = id
        self.n_in = n_in
        self.weights = MM.rand(
            self.n_in,
            1,  # one weight per edge
            weights_range[0],
            weights_range[1],
        )

        self.xin = MV(self.n_in)
        self.xmid = MV(self.n_in)
        self.xout = 0

        self.bias = INIT_BIAS

        self.dxout_dxmid = MV(self.n_in)
        self.dxout_dbias = 0
        self.dxmid_dw = MM(self.n_in, 1)
        self.dxmid_dxin = MV(self.n_in)
        self.dxout_dxin = MV(self.n_in)
        self.dxout_dw = MM(self.n_in, 1)
        self.dloss_dw = MM(self.n_in, 1)
        self.dloss_dbias = 0

        self.activation_input = 0
        # A ReLU on the output neuron can only ever emit values >= 0 and, once
        # its pre-activation goes negative, has zero derivative -- the network
        # then predicts 0 forever. Regression outputs stay linear.
        self.activation = identity if linear_output else Self.ACTIVATION_FUNC

        self.unit_vec = MV(self.n_in, 1.0)

    ## common to all neuron types

    def __call__(mut self, xin: MV, phi_mat: MM, phi_der_mat: MM) -> SD:
        MN.inplace_copy(self.xin, xin)

        # forward pass: compute neuron's output
        self.calc_xmid(phi_mat)
        self.calc_xout()

        # compute internal derivatives
        self.calc_dxout_dxmid()
        self.calc_dxout_dbias()
        self.calc_dxmid_dw(phi_mat)
        self.calc_dxmid_dxin(phi_der_mat)

        # compute external derivativesdxout_dxin
        self.calc_dxout_dxin()
        self.calc_dxout_dw()

        # return neuron output
        return self.xout

    def calc_dxout_dxin(self):
        MN.inplace_copy(self.dxout_dxin, self.dxout_dxmid * self.dxmid_dxin)

    def get_dxout_dxin(self) -> MV:
        return self.dxout_dxin.copy()

    def calc_dxout_dw(self):
        MN.inplace_copy(
            self.dxout_dw, MN.diag(self.dxout_dxmid) @ self.dxmid_dw
        )

    def update_dloss_dw_dbias(mut self, dloss_dxout: SD):
        self.dloss_dw += self.dxout_dw * dloss_dxout
        self.dloss_dbias += self.dxout_dbias * dloss_dxout

    def gradient_descent(mut self, learning_rate: SD):
        self.weights -= learning_rate * self.dloss_dw
        self.bias -= learning_rate * self.dloss_dbias

    def zero_dloss_dw(self):
        self.dloss_dw.zero()

    def zero_dloss_dbias(mut self):
        self.dloss_dbias = 0.0

    ## nn specific

    def calc_xmid(self, phi_mat: MM):
        MN.inplace_copy(self.xmid, self.weights.get_col(0) * self.xin)

    def calc_xout(mut self):
        self.activation_input = MN.sum(self.xmid) + self.bias
        self.xout = self.activation(self.activation_input, False)

    def calc_dxout_dxmid(mut self):
        self.dxout_dxmid = (
            self.activation(self.activation_input, True) * self.unit_vec
        )

    def calc_dxout_dbias(mut self):
        self.dxout_dbias = self.activation(self.activation_input, True)

    def calc_dxmid_dw(mut self, phi_mat: MM):
        self.dxmid_dw = MM(self.xin.size, 1, self.xin)

    def calc_dxmid_dxin(mut self, phi_der_mat: MM):
        self.dxmid_dxin = self.weights.flatten()

    @staticmethod
    def phi_caching_capable() -> Bool:
        return False
