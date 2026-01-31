# python var_exp.py --dense-block block1 --mobile-block conv1 --mobile-iter 1
# python var_exp.py --dense-block block1 --mobile-block conv1 --mobile-iter 12
# python var_exp.py --dense-block block1 --mobile-block conv1 --mobile-iter 25
# python var_exp.py --dense-block block1 --mobile-block conv1 --mobile-iter 50
# python var_exp.py --dense-block block1 --mobile-block conv1 --mobile-iter 100

# python var_exp.py --dense-block block1 --mobile-block conv2 --mobile-iter 1
# python var_exp.py --dense-block block1 --mobile-block conv2 --mobile-iter 12
# python var_exp.py --dense-block block1 --mobile-block conv2 --mobile-iter 25
# python var_exp.py --dense-block block1 --mobile-block conv2 --mobile-iter 50
# python var_exp.py --dense-block block1 --mobile-block conv2 --mobile-iter 100

dense="block1"
mobile="conv2"

python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 1
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 12
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 25
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 50
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 100
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 150
python var_exp.py --dense-block ${dense} --mobile-block ${mobile} --mobile-iter 200