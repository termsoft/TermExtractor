import datasets
import getopt
import glob
import os
import sys
from tdata import save_dataset


def terminate(msg):
    print(msg)
    exit(1)


def merge_datasets(files):
    ds = None
    for d in files:
        d = datasets.load_from_disk(d)
        if ds is None:
            ds = d
        else:
            ds = datasets.concatenate_datasets((ds, d))
    return ds


options = "t:v:o:"
long_options = ["test=", "validation=", "out="]
test_split = 0.0
validation_split = 0.0
train_files = []
output_dest = None

try:
    opts, args = getopt.getopt(sys.argv[1:], options, long_options)
    for opt, arg in opts:
        if opt in ("-t", "--test"):
            test_split = arg
        elif opt in ("-v", "--validation"):
            validation_split = arg
        elif opt in ("-o", "--out"):
            output_dest = arg
except getopt.error as err:
    terminate(f"Error: {str(err)}")

if args:
    for f in args:
        train_files.extend(glob.glob(f))

try:
    test_split = float(test_split)
    test_files = None
except ValueError:
    test_split = test_split.split(";")
    test_files = []
    for f in test_split:
        test_files.extend(glob.glob(f))

try:
    validation_split = float(validation_split)
    validation_files = None
except ValueError:
    validation_split = validation_split.split(";")
    validation_files = []
    for f in validation_split:
        validation_files.extend(glob.glob(f))

if not train_files:
    terminate("Provide training data.")
if output_dest is None:
    terminate("Output directory must be specified.")
else:
    os.makedirs(output_dest, exist_ok=True)

train_dataset = merge_datasets(train_files)
train_dataset = train_dataset.shuffle()
if test_files is None:
    test_dataset = None
else:
    test_dataset = merge_datasets(test_files)
if validation_files is None:
    validation_dataset = None
else:
    validation_dataset = merge_datasets(validation_files)
if test_dataset is None and validation_dataset is None:
    ds = train_dataset.train_test_split(test_size=test_split+validation_split)
    train_dataset = ds["train"]
    if test_split > 0:
        split_size = test_split + validation_split
        ds = ds["test"].train_test_split(test_size=validation_split/split_size)
        test_dataset = ds["train"]
        validation_dataset = ds["test"]
    else:
        test_dataset = None
        validation_dataset = ds["test"]
elif test_dataset is None:
    ds = train_dataset.train_test_split(test_size=test_split)
    train_dataset = ds["train"]
    validation_dataset = ds["test"]
elif validation_dataset is None:
    ds = train_dataset.train_test_split(test_size=validation_split)
    train_dataset = ds["train"]
    validation_dataset = ds["test"]
save_dataset(output_dest, train_dataset, test_dataset, validation_dataset)


