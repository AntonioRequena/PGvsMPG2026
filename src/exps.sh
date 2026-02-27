#!/bin/bash

# MPG
python -u Experiments.py --bbdd medical --case MPG --cls MLkNN &> MPG_MLkNN.log
python -u Experiments.py --bbdd medical --case MPG --cls LabelPowerset &> MPG_LP.log
python -u Experiments.py --bbdd medical --case MPG --cls BRkNNaClassifier &> MPG_BRkNN.log

# Metamethod1
python -u Experiments.py --bbdd medical --case Metamethod1 --cls MLkNN &> Metamethod1_MLkNN.log
python -u Experiments.py --bbdd medical --case Metamethod1 --cls LabelPowerset &> Metamethod1_LP.log
python -u Experiments.py --bbdd medical --case Metamethod1 --cls BRkNNaClassifier &> Metamethod1_BRkNN.log

# Metamethod2
python -u Experiments.py --bbdd medical --case Metamethod2 --cls MLkNN &> Metamethod2_MLkNN.log
python -u Experiments.py --bbdd medical --case Metamethod2 --cls LabelPowerset &> Metamethod2_LP.log
python -u Experiments.py --bbdd medical --case Metamethod2 --cls BRkNNaClassifier &> Metamethod2_BRkNN.log

# Metamethod3
python -u Experiments.py --bbdd medical --case Metamethod3 --cls MLkNN &> Metamethod3_MLkNN.log
python -u Experiments.py --bbdd medical --case Metamethod3 --cls LabelPowerset &> Metamethod3_LP.log
python -u Experiments.py --bbdd medical --case Metamethod3 --cls BRkNNaClassifier &> Metamethod3_BRkNN.log

# Decomposition1
python -u Experiments.py --bbdd medical --case Decomposition1 --cls MLkNN &> Decomposition1_MLkNN.log
python -u Experiments.py --bbdd medical --case Decomposition1 --cls LabelPowerset &> Decomposition1_LP.log
python -u Experiments.py --bbdd medical --case Decomposition1 --cls BRkNNaClassifier &> Decomposition1_BRkNN.log

# Plain1
python -u Experiments.py --bbdd medical --case Plain1 &> Plain1_kNN.log

# Plain2
python -u Experiments.py --bbdd medical --case Plain2 --cls MLkNN &> Plain2_MLkNN.log
python -u Experiments.py --bbdd medical --case Plain2 --cls LabelPowerset &> Plain2_LP.log
python -u Experiments.py --bbdd medical --case Plain2 --cls BRkNNaClassifier &> Plain2_BRkNN.log
