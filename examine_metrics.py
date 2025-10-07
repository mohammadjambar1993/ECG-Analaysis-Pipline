import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
import pandas as pd
from datetime import datetime
import plotly.express as px
from plotly.offline import plot
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import sys
from multiprocessing import Pool
from functools import partial

# imports for config file reading
import yaml
from box import Box
import shutil

# custom imports
import src.segment_data as segdata
import src.peak_metrics as calc_peak_met
import src.frequency_metrics as calc_freq_met
import src.plots as custom_plot
import src.filter_ecg as filter_ecg

# insert submodule paths
sys.path.insert(0, "./Externals/skiingen1_1_ABR_peakquality/")
import main_ABR as abr
import ABR_backend as b_abr

del sys.path[0]

sys.path.insert(0, "./Externals/skiin_parsers/")
import Externals.skiin_parsers.read_csv as rdcsv

import Externals.skiin_parsers.read_bin as rdbin
import Externals.skiin_parsers.preprocess as pre

del sys.path[0]

from pathlib import Path

import logging

logging.basicConfig(
    filename="test.log",
    level=logging.DEBUG,
    format="%(asctime)s:%(levelname)s:%(message)s"
    )

SAMPLES_PER_PCKT = 24
FS = 320
TIME_PER_PCKT = SAMPLES_PER_PCKT / FS


def load_sig(path,day, filename):
    """Load variables from pickle file."""
    path = path/day/filename
    with path.open(mode='rb') as fp:
        sig = pickle.load(fp)
    return sig

if __name__ == "__main__":
        # ---- Settings and Folders ----
    config_filename = Path("./config/config_metrics.yml")

    with config_filename.open(mode="r") as ymlfile:
        cfg = Box(yaml.safe_load(ymlfile))

    # settings
    fs = cfg.settings.fs
    num_ch = cfg.settings.num_ch
    calc = cfg.settings.calc


    # folders
    folder = Path(cfg.folders.folder)
    datarootpath = folder / cfg.folders.datarootpath
    log_folder = folder / cfg.folders.log_folder
    sections_folder = folder / cfg.folders.sections_folder

    # where processed pickle files are saved
    save_path = datarootpath/(cfg.settings.IDs[0] + cfg.folders.save_path)

    cntrl = "2023-05-02  11:04:51"
    t = "2023-05-02  11:04:51"

    control = datetime.strptime(cntrl, "%Y-%m-%d %H:%M:%S").date()
    tpe = datetime.strptime(t, "%Y-%m-%d %H:%M:%S").date()

    day = "Day0"
    
    freq_met, x_freq_met, _, _ = load_sig(save_path,day,"4_freq_metrics.txt")
    peak_met, x_peak_met, seg_templates, seg_r_temp, _ = load_sig(save_path,day,"4_peak_metrics.txt")
    
    data_df = pd.DataFrame()
    data_df['time'] = x_peak_met[0]
    data_df['val'] = peak_met[0][0]
    
    filt_df = data_df[(data_df['time'].dt.time >= pd.to_datetime('9:30').time()) &
                        (data_df['time'].dt.time <= pd.to_datetime('16:30').time())]
