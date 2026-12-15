


import pandas as pd 
import os

def read_dataset_columns (path):
    data = pd.read_csv(path)
    columns = data.columns.to_list()

    print("Dataset columns are:", columns)


def main(): 
    csv_file_path = os.path.jpoin(os.path.dirname(__file__), 'soh_full.csv')

    read_dataset_columns(csv_file_path)