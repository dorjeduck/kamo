from std.random import seed
from std.time import perf_counter

from kamo import MN, MM, MV, SD, SD2
from kamo.feed_forward_network import FullyConnectedLayer
from kamo.func.loss import LossFunction, SquaredLoss
from kamo.libs.mopro import progress_bar, BarSettings
from kamo.neuron import NeuronType
from kamo.utils import str_maxlen


struct FeedForward[NT: NeuronType, LF: LossFunction, PHI_CACHING: Bool = True]:
    var layers: List[FullyConnectedLayer[Self.NT, Self.PHI_CACHING]]
    var layer_len: List[Int]
    var learning_rate: SD
    var n_layers: Int
    var loss_hist: MV

    var loss: Self.LF

    def __init__(
        out self,
        var layer_len: List[Int],
        num_trainable_edge_params: Int,
        learning_rate: SD = 0.01,
        weights_range: SD2 = SD2(-1.0, 1.0),
        seed_val: Int = -1,
    ):
        self.layer_len = layer_len^
        self.learning_rate = learning_rate
        self.n_layers = len(self.layer_len) - 1
        self.layers = List[FullyConnectedLayer[Self.NT, Self.PHI_CACHING]](
            capacity=self.n_layers
        )

        if seed_val == -1:
            seed(Int(perf_counter()))
        else:
            seed(seed_val)

        self.loss_hist = MV(0)

        self.loss = Self.LF(self.layer_len[len(self.layer_len) - 1])

        for ii in range(self.n_layers):
            self.layers.append(
                FullyConnectedLayer[Self.NT, Self.PHI_CACHING](
                    ii,
                    self.layer_len[ii],
                    self.layer_len[ii + 1],
                    num_trainable_edge_params,
                    weights_range,
                    ii == self.n_layers - 1,
                )
            )


    def __call__(mut self, x: MV) -> MV:
        # forward pass
        var x_in_out = x.copy()

        for l in range(self.n_layers):
            x_in_out = self.layers[l](x_in_out)

        return x_in_out^

    def __call__(mut self, x_batch: MM) -> MM:
        # batch forward pass

        var res = MM(x_batch.rows, self.layer_len[len(self.layer_len) - 1])

        for i in range(x_batch.rows):
            res.insert_row(i, self(x_batch.get_row(i)))

        return res^

    def backprop(mut self):
        # gradient backpropagation
        var delta = self.layers[len(self.layers) - 1].update_grad(
            self.loss.get_dloss_dy()
        )

        for ll in range(self.n_layers - 2, -1, -1):
            delta = self.layers[ll].update_grad(delta)

    def gradient_descent_par(mut self):
        # update parameters via gradient descent
        for i in range(len(self.layers)):
            for j in range(len(self.layers[i].neurons)):
                self.layers[i].neurons[j].gradient_descent(self.learning_rate)

    def train(
        mut self,
        x_train: MM,
        y_train: MM,
        n_iter_max: Int = 10000,
        loss_tolerance: SD = 0.01,
    ):
        self.loss_hist = MV(n_iter_max)

        def _iter(it: Int, mut bs: BarSettings) {
            mut self, imm x_train, imm y_train, imm loss_tolerance
        } -> Bool:
            var loss: SD = 0.0  # reset loss

            # zero grad
            for i in range(len(self.layers)):
                self.layers[i].zero_grad(
                    which=["weights", "bias"]
                )  # reset gradient wrt par to zero

            for ii in range(x_train.rows):
                # forward pass
                var x_out = self(x_train.get_row(ii))

                # accumulate loss
                loss += self.loss(x_out, y_train.get_row(ii))

                # zero
                for i in range(len(self.layers)):
                    self.layers[i].zero_grad(which=["xin"])

                # backward propagation
                self.backprop()

            self.loss_hist[it] = loss

            if loss < loss_tolerance:
                bs.postfix = (
                    "loss: " + str_maxlen(String(loss), 6) + ", Convergence!"
                )
                return False
            if it % 1 == 0:
                bs.postfix = "loss: " + str_maxlen(String(loss), 6)

            # update parameters

            self.gradient_descent_par()

            return True

        progress_bar(
            n_iter_max, _iter, bar_size=10, bar_fill="🔥", bar_empty="  "
        )
