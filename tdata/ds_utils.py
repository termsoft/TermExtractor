import os
from datasets import DatasetDict


def save_dataset(file, train, test, validation):
    ds_dict = {"train": train}
    if test is not None:
        ds_dict["test"] = test
    if validation is not None:
        ds_dict["validation"] = validation
    ds_dict = DatasetDict(ds_dict)
    ds_dict.save_to_disk(file)
    with open(os.path.join(file, "info.txt"), mode='w') as f:
        f.write(f"train split: {len(ds_dict['train']) if 'train' in ds_dict else '0'} examples\n")
        f.write(f"test split: {len(ds_dict['test']) if 'test' in ds_dict else '0'} examples\n")
        f.write(f"validation split: {len(ds_dict['validation']) if 'validation' in ds_dict else '0'} examples\n")
    print(f"Dataset saved to: {file}.")


def load_dataset(file):
    dataset = DatasetDict.load_from_disk(file)
    return dataset
