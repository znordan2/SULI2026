# utilities.py
#
# File contains basic defintions used by various programs

import os

try:
    import h5py
except ImportError:
    pass


def get_parent_directory() -> str:
    """
    Returns the parent directory of the repository (one level up from this
    file's directory), regardless of what the repository's checkout folder
    is named.
    """
    path = os.path.dirname(os.path.realpath(__file__))
    path = os.path.dirname(path) + "/"
    return path


def combine_paths(values=[]) -> str:
    """
    Figures out the path for the current os based off of the parent
    directory of where this file is located

    example calls: values = ["config_files", "config_general.yaml"]
    """
    path = os.path.dirname(os.path.realpath(__file__))
    path = os.path.dirname(path)
    for val in values:
        path = os.path.join(path, val)
    return path


def read_h5(path):
    data = {}
    with h5py.File(path, "r") as f:
        for dset in traverse_datasets(f):
            cols = dset.strip().split("/")[1:]
            ensure_path(data=data, path=cols, default=f[dset][()])
    return data


def search_for_file(path="", string_list=[], return_all=False):
    """
    Searches the self.info['SAVE_DATA_PATH'] directory for a file containing
    the strings within in the string list. Returns the full file path

    INPUT
        string_list :: List of strings to search for. e.g. [178555, ch_1]

    OUTPUT
        path of file(s) found, depending if the user has return_all set to True or False
    """

    try:
        files = os.listdir(path)
        found = []
        for file in files:
            if all(k in file for k in string_list):
                found.append(file)

        if len(found) > 1 and not return_all:
            print(f"\n--- WARNING ---")
            print(
                f"Multiple files found using sting_list {string_list} in search_for_file:"
            )
            for file in found:
                print(f"{file}")
            print(f"Returning file {found[0]}")
            print(f"---------------")

        if return_all:
            return found
        else:
            return found[0]

    except Exception as e:
        print(f"An error occured in search_for_file, {e}")


# ------------------------------
# ---- INTERNAL DEFINITIONS ----
# ------------------------------


def traverse_datasets(hdf_file):
    # Taken from: https://stackoverflow.com/questions/51548551/reading-nested-h5-group-into-numpy-array
    def h5py_dataset_iterator(g, prefix=""):
        for key in g.keys():
            item = g[key]
            path = f"{prefix}/{key}"
            if isinstance(item, h5py.Dataset):  # test for dataset
                yield (path, item)
            elif isinstance(item, h5py.Group):  # test for group (go down)
                yield from h5py_dataset_iterator(item, path)

    for path, _ in h5py_dataset_iterator(hdf_file):
        yield path


def ensure_path(data, path, default=None, default_func=lambda x: x):
    """
    # Taken from: https://stackoverflow.com/questions/16333296/how-do-you-create-nested-dict-in-python
    Function:

    - Ensures a path exists within a nested dictionary

    Requires:

    - `data`:
        - Type: dict
        - What: A dictionary to check if the path exists
    - `path`:
        - Type: list of strs
        - What: The path to check

    Optional:

    - `default`:
        - Type: any
        - What: The default item to add to a path that does not yet exist
        - Default: None

    - `default_func`:
        - Type: function
        - What: A single input function that takes in the current path item (or default) and adjusts it
        - Default: `lambda x: x` # Returns the value in the dict or the default value if none was present
    """
    if len(path) > 1:
        if path[0] not in data:
            data[path[0]] = {}
        data[path[0]] = ensure_path(
            data=data[path[0]],
            path=path[1:],
            default=default,
            default_func=default_func,
        )
    else:
        if path[0] not in data:
            data[path[0]] = default
        data[path[0]] = default_func(data[path[0]])
    return data
