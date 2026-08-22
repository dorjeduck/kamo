from kamo import MN, MM, MV, SD, SD2
from . import NeuronID


trait NeuronType(Copyable, Deinitable, Movable):
    def __init__(
        out self,
        id: NeuronID,
        n_in: Int,
        num_trainable_edge_params: Int,
        weights_range: SD2,
        calc_phi_mat: Bool = True,
        linear_output: Bool = False,
    ):
        ...

    ## common

    def __call__(mut self, xin: MV, phi_mat: MM, phi_mat_der: MM) -> SD:
        ...

    def calc_dxout_dxin(self):
        ...

    def calc_dxout_dw(self):
        ...

    def update_dloss_dw_dbias(mut self, dloss_dxout: SD):
        ...

    def gradient_descent(mut self, learning_rate: SD):
        ...

    def get_dxout_dxin(self) -> MV:
        ...

    def zero_dloss_dw(self):
        ...

    def zero_dloss_dbias(mut self):
        ...

    # neuron type specific

    def calc_xmid(self, phi_mat: MM):
        ...

    def calc_xout(mut self):
        ...

    def calc_dxout_dxmid(mut self):
        ...

    def calc_dxmid_dw(mut self, phi_mat: MM):
        ...

    def calc_dxmid_dxin(mut self, phi_der_mat: MM):
        ...

    def calc_dxout_dbias(mut self):
        ...

    @staticmethod
    def phi_caching_capable() -> Bool:
        """Whether one neuron's phi matrix can be reused by the whole layer."""
        return False
