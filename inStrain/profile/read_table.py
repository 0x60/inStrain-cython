"""
Read pair -> mismatch level for every read pair that passed filtering, shared by profile workers

The table lives in two .npy files that every worker memory-maps read-only, so the operating
system keeps one copy of it in the page cache however many workers there are. Profile commands
then carry only a scaffold name instead of that scaffold's whole read -> mismatch dictionary.

Within each scaffold, names are sorted byte-wise and stored at one fixed width (zero-padded, as
numpy's "S" dtype does), so a read is found by binary search on its exact name.
"""

import os
import shutil
import tempfile

import numpy as np

NAMES_FILE = 'names.npy'
MMS_FILE = 'mms.npy'


class ScaffoldReads():
    """
    The filtered read pairs of one scaffold: sorted names and their mismatch levels

    Accepted by profile_split wherever a scaffold's read -> mismatch dictionary is
    """

    def __init__(self, names, mms, from_sets):
        self.names = names          # sorted numpy "S" array
        self.mms = mms              # int64 array, same order as names
        self.from_sets = from_sets  # True if built without mismatch levels (--skip_mm_profiling)

    def __len__(self):
        return len(self.names)

    def get(self, name, default=None):
        """Mismatch level of a read, as the source dictionary had it, or default if it's not here"""
        key = name.encode('ascii') if isinstance(name, str) else name
        if len(key) > self.names.dtype.itemsize:
            return default
        i = int(np.searchsorted(self.names, key))
        if i == len(self.names) or self.names[i] != key:
            return default
        return 0 if self.from_sets else self.mms[i]

    def __contains__(self, name):
        return self.get(name) is not None


class ReadLevelTable():
    """
    Read pair -> mismatch level for every scaffold, in memory-mapped files

    Pickles as the folder location and the scaffold index only; each process maps the files
    itself the first time it needs them.
    """

    def __init__(self, folder, scaffold_index, from_sets):
        self.folder = folder
        self.scaffold_index = scaffold_index  # scaffold -> (offset, count)
        self.from_sets = from_sets
        self._names = None
        self._mms = None

    @classmethod
    def build(cls, sR2M, parent_folder):
        """
        Write a table for sR2M into a new folder under parent_folder

        Args:
            sR2M: scaffold -> {read name: mismatches}, or scaffold -> set of read names
            parent_folder: where to make the table's folder

        Returns:
            ReadLevelTable
        """
        from_sets = any(isinstance(reads, set) for reads in sR2M.values())
        total = sum(len(reads) for reads in sR2M.values())
        width = max((len(name) for reads in sR2M.values() for name in reads), default=1)

        folder = tempfile.mkdtemp(prefix='read_levels_', dir=parent_folder)
        if total == 0:
            return cls(folder, {scaff: (0, 0) for scaff in sR2M}, from_sets)
        names_out = np.lib.format.open_memmap(os.path.join(folder, NAMES_FILE), mode='w+',
                                              dtype='S{0}'.format(width), shape=(total,))
        mms_out = np.lib.format.open_memmap(os.path.join(folder, MMS_FILE), mode='w+',
                                            dtype=np.int64, shape=(total,))

        scaffold_index = {}
        offset = 0
        for scaff, reads in sR2M.items():
            count = len(reads)
            scaffold_index[scaff] = (offset, count)
            if count > 0:
                names = np.array(list(reads), dtype='S{0}'.format(width))
                order = np.argsort(names, kind='stable')
                names_out[offset:offset + count] = names[order]
                if from_sets:
                    mms_out[offset:offset + count] = 0
                else:
                    mms = np.fromiter(reads.values(), dtype=np.int64, count=count)
                    mms_out[offset:offset + count] = mms[order]
            offset += count

        names_out.flush()
        mms_out.flush()
        del names_out, mms_out

        return cls(folder, scaffold_index, from_sets)

    def scaffold(self, scaff):
        """The ScaffoldReads of one scaffold; raises KeyError for a scaffold not in the table"""
        offset, count = self.scaffold_index[scaff]
        if count == 0:
            # numpy can't memory-map an empty array
            return ScaffoldReads(np.zeros(0, dtype='S1'), np.zeros(0, dtype=np.int64), self.from_sets)
        if self._names is None:
            self._names = np.load(os.path.join(self.folder, NAMES_FILE), mmap_mode='r')
            self._mms = np.load(os.path.join(self.folder, MMS_FILE), mmap_mode='r')
        return ScaffoldReads(self._names[offset:offset + count],
                             self._mms[offset:offset + count], self.from_sets)

    def remove(self):
        """Delete the table's files"""
        self._names = None
        self._mms = None
        shutil.rmtree(self.folder, ignore_errors=True)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_names'] = None
        state['_mms'] = None
        return state
