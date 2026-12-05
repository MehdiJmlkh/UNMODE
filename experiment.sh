#!/bin/bash

python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_2 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_3 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_4 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_5 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_6 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_7 --alg classifier
python3 src/novelty_bench/partition.py --eval-dir experiments/20260825_1011/generations/round_8 --alg classifier
