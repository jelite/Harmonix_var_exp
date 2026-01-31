dense="block1"
mobile="conv2"

nsys profile -t cublas,cudnn,cuda,nvtx --cuda-graph-trace node -o gh150 python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 150


# nsys profile -t cublas,cudnn,cuda,nvtx --cuda-graph-trace node python var_exp_mobilenet_ranges.py