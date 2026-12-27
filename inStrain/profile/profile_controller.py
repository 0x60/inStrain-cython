"""
This handles the argument parsing and logic for profiling bam files
"""

# Import packages
import os
import copy
import queue
import pysam
import logging
import pandas as pd
from tqdm import tqdm
import multiprocessing
from collections import defaultdict, deque

import inStrain.logUtils
import inStrain.SNVprofile
import inStrain.GeneProfile

import inStrain.profile.linkage
import inStrain.profile.profile_utilities
import inStrain.profile.snv_utilities


# Tasks queued per worker process at a time; few, so merges get in ahead of later splits
TASKS_PER_WORKER = 2


class BamProfileController(object):
    """
    Handle the logic of profiling
    """

    def __init__(self, bam, Fdb, read_table, ISP_loc, **kwargs):
        """
        The requirements are bam, Fdb, and read_table

        Arguments:
            bam = location of .bam file
            Fdb = dictionary listing fasta locations to profile
            read_table = ReadLevelTable of scaffold -> read pair -> number of mm
            ISP_loc = location of ISP profile to store results
        """
        self.bam_loc = bam
        self.read_table = read_table
        self.Fdb = Fdb
        self.ISP_loc = ISP_loc
        self.kwargs = kwargs

    def main(self):
        """
        Profile the bam with inStrain using the options in kwargs
        """
        # Get arguments
        self.gen_prof_args()

        # Generate commands
        self.make_profile_commands()

        # Run the multiprocessing
        self.run_profile_processing()

        # Return the results as an SNVprofile
        return self.ISP

    def gen_prof_args(self):
        """
        Generate a set of arguments to be passed to prepare_comands
        """
        # Make a special copy of the arguments, leaving out the scaffold sequences (copying
        # them would keep a second copy of the whole .fasta in memory)
        profArgs = {k: copy.deepcopy(v) for k, v in self.kwargs.items() if k != 's2s'}
        self.scaff2sequence = self.kwargs['s2s']
        self.profArgs = profArgs

        # What split workers need: sent once per worker, not with every command group
        self.worker_args = {k: v for k, v in profArgs.items() if k != 's2p'}
        self.scaffold_num = len(self.Fdb['scaffold'].unique())

        # Generate the null model
        fdr = profArgs.get('fdr', 1e-6)
        null_loc = os.path.dirname(__file__) + '/../helper_files/NullModel.txt'
        null_model = inStrain.profile.snv_utilities.generate_snp_model(null_loc, fdr=fdr)
        self.null_model = null_model

        # Parse for ProfileGenes as needed
        if self.kwargs.get('gene_file') is not None:
            self.gen_genes_args()
        else:
            self.profile_genes = False

    def gen_genes_args(self):
        """
        Parse arguments as needed to profile genes during the "merge" step
        """
        gene_file = self.kwargs.get('gene_file')

        inStrain.logUtils.log_checkpoint('Profile', 'Loading_genes', 'start')
        scaff2geneinfo, scaff2gene2sequence = inStrain.GeneProfile.parse_genes(gene_file, **self.kwargs)

        # Filter gene database to relevant scaffolds
        scaffs = set(self.scaff2sequence.keys())
        for scaff in scaffs:
            if scaff not in scaffs:
                del scaff2geneinfo[scaff]

        self.profile_genes = True
        self.scaff_2_gene_database = scaff2geneinfo
        self.scaff2gene2sequence = scaff2gene2sequence
        inStrain.logUtils.log_checkpoint('Profile', 'Loading_genes', 'end')

    def make_profile_commands(self):
        """
        Make a set of commands to run with profile
        """
        logging.debug('Creating commands')

        cmd_groups, s2splits = prepare_commands(self.Fdb, self.bam_loc,
                                                self.scaff2sequence, self.profArgs)
        self.cmd_groups = cmd_groups
        self.s2splits = s2splits

        # A scaffold with one split is merged by the worker that profiles it; the others are
        # merged once all of their splits are back
        self.scaffolds_to_merge = {}
        for scaff, splits in s2splits.items():
            Sprofile = inStrain.profile.profile_utilities.ScaffoldSplitObject(splits)
            Sprofile.scaffold = scaff
            Sprofile.profile_genes = self.profile_genes
            if self.profile_genes:
                self.add_gene_info(Sprofile)
            self.scaffolds_to_merge[scaff] = Sprofile

        for cmds in cmd_groups:
            for cmd in cmds:
                if s2splits[cmd.scaffold] == 1:
                    cmd.merge = self.scaffolds_to_merge.pop(cmd.scaffold)

        logging.debug('There are {0} cmd groups'.format(len(cmd_groups)))

    def run_profile_processing(self):
        """
        Do the actual multiprocessing involved
        """
        # Profile splits and merge scaffolds
        self.run_profile_tasks()

        # Collate and return results
        ISP = inStrain.profile.profile_utilities.gen_snv_profile(
            [s for s in self.Sprofiles if s is not None],
            ISP_loc=self.ISP_loc,
            **self.kwargs)

        # Store gene stuff if you have it
        if self.profile_genes:
            ISP.store('genes_fileloc', self.kwargs.get('gene_file'), 'value',
                      'Location of genes file that was used to call genes')

            gdb = pd.concat([x for x in self.scaff_2_gene_database.values()])
            ISP.store('genes_table', gdb, 'pandas',
                      'Location of genes in the associated genes_file')

            if self.kwargs.get('store_everything', False):
                ISP.store('scaff2gene2sequence', self.scaff2gene2sequence, 'pickle',
                          'Dicitonary of scaffold -> gene -> nucleotide sequence')

        self.ISP = ISP

    def run_profile_tasks(self):
        """
        Profile every split, and merge each scaffold as soon as all of its splits are done

        Splits of multi-split scaffolds come back to this process and wait here only until
        their scaffold is complete; merges go out ahead of further splits. With more than one
        process, only a few tasks per worker are queued at a time, so merges don't wait behind
        every split
        """
        p = int(self.kwargs.get('processes', 6))

        # Commands (and their sequences) are freed as they are sent
        self.split_tasks = deque(('split', cmds) for cmds in self.cmd_groups)
        self.cmd_groups = None
        self.merge_tasks = deque()
        self.splits_done = defaultdict(int)
        self.scaff2Sprofile = {}

        total = len(self.split_tasks) + len(self.scaffolds_to_merge)
        self.pbar = tqdm(desc='Profiling splits and merging scaffolds: ', total=total)
        try:
            if p > 1:
                self.run_profile_tasks_multi(p)
            else:
                samfile = pysam.AlignmentFile(self.bam_loc)
                task = self.next_task()
                while task is not None:
                    self.handle_result(inStrain.profile.profile_utilities.run_profile_task(
                        task, samfile, self.null_model, self.worker_args, self.read_table))
                    task = self.next_task()
        finally:
            self.pbar.close()

        assert len(self.scaffolds_to_merge) == 0, list(self.scaffolds_to_merge.keys())

        # Same order as the scaffolds were profiled in, however the tasks finished
        self.Sprofiles = [self.scaff2Sprofile[s] for s in self.s2splits if s in self.scaff2Sprofile]

    def run_profile_tasks_multi(self, p):
        """
        Run the tasks on p worker processes
        """
        inStrain.logUtils.log_checkpoint("Profile", "initialize_multiprocessing", "start")
        ctx = multiprocessing.get_context('spawn')
        task_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        inStrain.logUtils.log_checkpoint("Profile", "initialize_multiprocessing", "end")

        inStrain.logUtils.log_checkpoint("Profile", "SpawningSplitWorkers", "start")
        self.processes = []
        for i in range(0, p):
            self.processes.append(ctx.Process(
                target=inStrain.profile.profile_utilities.profile_worker,
                args=(task_queue,
                      self.result_queue,
                      self.null_model,
                      self.bam_loc,
                      self.worker_args,
                      self.read_table)))
        for proc in self.processes:
            proc.start()
        inStrain.logUtils.log_checkpoint("Profile", "SpawningSplitWorkers", "end")

        try:
            queued = 0
            while True:
                while queued < TASKS_PER_WORKER * p:
                    task = self.next_task()
                    if task is None:
                        break
                    task_queue.put(task)
                    queued += 1
                if queued == 0:
                    break

                self.handle_result(self.get_result())
                queued -= 1

            for proc in self.processes:
                task_queue.put(None)
            for proc in self.processes:
                proc.join(timeout=60)

        finally:
            inStrain.logUtils.log_checkpoint("Profile", "TerminatingSplitWorkers", "start")
            for proc in self.processes:
                if proc.is_alive():
                    proc.terminate()
            inStrain.logUtils.log_checkpoint("Profile", "TerminatingSplitWorkers", "end")

    def next_task(self):
        """
        The next task to run (merges first), or None if there is nothing to run now
        """
        if len(self.merge_tasks) > 0:
            return self.merge_tasks.popleft()
        if len(self.split_tasks) > 0:
            return self.split_tasks.popleft()
        return None

    def get_result(self):
        """
        Wait for the next result from a worker; fail instead of waiting forever if one died
        """
        while True:
            try:
                return self.result_queue.get(timeout=60)
            except queue.Empty:
                dead = [proc for proc in self.processes if not proc.is_alive()]
                if len(dead) > 0:
                    raise Exception("{0} profile worker(s) stopped unexpectedly (exit codes {1}); "
                                    "a worker can be killed for running out of memory".format(
                                    len(dead), [proc.exitcode for proc in dead]))

    def handle_result(self, result):
        """
        Record a task's result, and queue merges for scaffolds whose splits are now all done
        """
        splits, Sprofiles, log = result
        logging.debug(log)

        for scaff, number, Split in splits:
            Sprofile = self.scaffolds_to_merge[scaff].update_splits(number, Split)
            self.splits_done[scaff] += 1
            if self.splits_done[scaff] == Sprofile.number_splits:
                self.merge_tasks.append(('merge', [self.scaffolds_to_merge.pop(scaff)]))

        for Sprofile in Sprofiles:
            if Sprofile is not None:
                logging.debug(Sprofile.merge_log)
                self.scaff2Sprofile[Sprofile.scaffold] = Sprofile

        self.pbar.update(1)

    def add_gene_info(self, Sprofile):
        if Sprofile.scaffold in self.scaff_2_gene_database:
            Sprofile.gene_database = self.scaff_2_gene_database[Sprofile.scaffold]
            Sprofile.gene2sequence = self.scaff2gene2sequence[Sprofile.scaffold]
        else:
            return



class profile_command():
    """
    This is a stupid object that just holds the arguments to profile a split
    """

    def __init__(self):
        pass


def prepare_commands(Fdb, bam, scaff2sequence, args):
    """
    Make and iterate profiling commands
    Doing it in this way makes it use way less RAM
    """

    # Make the SplitProfile command groups
    processes = args.get('processes', 6)
    s2p = args.get('s2p', None)
    if s2p is not None:
        SECONDS = min(60,
                      sum(calc_estimated_runtime(s2p[scaff]) for scaff in Fdb['scaffold'].unique()) / (processes + 1))
    else:
        SECONDS = 60

    cmd_groups = []
    s2splits = {}

    seconds = 0
    cmds = []
    for scaff, db in Fdb.groupby('scaffold'):
        s2splits[scaff] = len(db)

        for i, row in db.iterrows():

            # make this command
            start = int(row['start'])
            end = int(row['end'])

            cmd = profile_command()
            cmd.scaffold = scaff
            cmd.samfile = bam
            cmd.start = start
            cmd.end = end
            cmd.split_number = int(row['split_number'])
            cmd.sequence = scaff2sequence[scaff][start:end + 1]
            cmd.merge = None

            # Add estimated seconds
            seconds += calc_estimated_runtime(s2p[scaff]) / s2splits[scaff]
            cmds.append(cmd)

            # See if you're done
            if seconds >= SECONDS:
                cmd_groups.append(cmds)
                seconds = 0
                cmds = []

    if len(cmds) > 0:
        cmd_groups.append(cmds)

    return cmd_groups, s2splits


def calc_estimated_runtime(pairs):
    """
    Based on the number of mapped pairs, guess how long the split will take
    """
    SLOPE_CONSTANT = 0.0061401594694834305
    return (pairs * SLOPE_CONSTANT) + 0.2
