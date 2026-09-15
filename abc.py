import pickle
import os
import shutil

datapath = 'data'
datasets = []
for data in os.listdir(datapath):
    dataset = os.path.join(datapath, data)
    datasets.append(os.path.join(dataset, 'split_fewshot'))

for rm_files in datasets:
    shutil.rmtree(rm_files)