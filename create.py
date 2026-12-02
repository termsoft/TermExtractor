import datasets
import getopt
import os
import pickle
import sys
from tdata import create


def terminate(msg):
    print(msg)
    exit(1)

options = "Buo:"
long_options = ["noB", "uncased", "out="]
noB = False
uncased = False
output_dest = None

try:
    opts, args = getopt.getopt(sys.argv[1:], options, long_options)
    for opt, arg in opts:
        if opt in ("-B", "--noB"):
            noB = True
        elif opt in ("-u", "--uncased"):
            uncased = True
        elif opt in ("-o", "--out"):
            output_dest = arg
except getopt.error as err:
    terminate(f"Error: {str(err)}")

if not args:
    terminate("Data source must be specified.")
if output_dest is None:
    terminate("Output dataset is not defined.")
else:
    os.makedirs(output_dest, exist_ok=True)

ds = None
for src in args:
    with open(src, mode="rb") as f:
        language, data = pickle.load(f)
        d = create(data, uncased=uncased, noB=noB)
        if ds is None:
            ds = d
        else:
            ds = datasets.concatenate_datasets((ds, d))
ds.save_to_disk(output_dest)