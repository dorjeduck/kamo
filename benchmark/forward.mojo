from std.time import perf_counter

from kamo import MN,MM,MV,SD,SD2
from kamo.feed_forward_network import FeedForward
from kamo.func.edge import GaussianRBF
from kamo.func.loss import CrossEntropyLoss
from kamo.neuron import NeuronType,NeuronKAN



def main() raises:

    comptime NUM_TRAINABLE_EDGE_PARAMS_BSPLINE = 8
    comptime PHI_CACHING = True
    comptime X_BOUNDS = SD2(-1,1)
    comptime SEED = 444

    var learning_rate_kan:SD = 0.01

    ## benchmark parameter
    var n_repeats = 10
    
    var num_pix = 28*28
    var num_rows = 60

    var path = 'data/mnist_csv/mnist_train.csv'

    var f = open(path,"r")
    var lines = f.read().split("\n")  
   
    var x_train = MM(num_rows,num_pix)
    var y_train = MM(num_rows,1)
    
    print("Loading data")

    for i in range(num_rows):
        var data = lines[i+1].split(",")
        y_train[i,0] = SD(atof(String(data[0])))
        for j in range(num_pix):
            x_train[i,j] = SD(atof(String(data[j+1])))
         
    var kan1 = FeedForward
        [
            NeuronKAN[GaussianRBF,X_BOUNDS],
            CrossEntropyLoss,
            PHI_CACHING
        ]
        (
            [num_pix, 64, 10],
            num_trainable_edge_params=NUM_TRAINABLE_EDGE_PARAMS_BSPLINE,
            learning_rate=learning_rate_kan,
            weights_range=SD2(-1, 1),
            seed_val=SEED
        )

    ## benchmark the forward pass

    print("Warming up")
    _ = kan1(x_train.get_row(0))

    print("Benchmarking", n_repeats, "passes over", num_rows, "samples")

    var start = perf_counter()
    for _ in range(n_repeats):
        for i in range(num_rows):
            _ = kan1(x_train.get_row(i))
    var elapsed = perf_counter() - start

    var n_forward = n_repeats * num_rows
    print("  total       :", elapsed, "s")
    print("  per sample  :", elapsed / Float64(n_forward) * 1000.0, "ms")
    print("  throughput  :", Float64(n_forward) / elapsed, "samples/s")
