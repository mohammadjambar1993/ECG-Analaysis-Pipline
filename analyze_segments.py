# -*- coding: utf-8 -*-
"""
Created on Tue Feb  7 23:19:00 2023

@author: Mohammad
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
import pandas as pd
import datetime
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

SAMPLES_PER_PCKT = 24
FS = 320
TIME_PER_PCKT = SAMPLES_PER_PCKT / FS


def save_sig(sig, path, filename):
    """Save variable as pickle file."""
    if not os.path.isdir(path):
        os.makedirs(path)
    with open(path + filename + ".txt", "wb") as fp:  # Pickling
        pickle.dump(sig, fp)


def load_sig(path, filename):
    """Load variables from pickle file."""
    with open(path + filename + ".txt", "rb") as fp:
        sig = pickle.load(fp)
    return sig


def create_folder(path, folder):
    """Create a directory if it does not exist."""
    if os.path.exists(path + folder):
        return path + folder
    else:
        os.makedirs(path + folder)
        return path + folder

def generate_sections_timestamp_app(folder, datafolder, sections_folder, band_order, day_order, overwrite=False, IDs=[]):
    log_names = sorted([x for x in os.listdir(log_folder) if "android" in x or "iphone" in x])
    if len(IDs) > 0:
        log_names = [x for x in log_names if x.split("-")[0] in IDs]
    else:
        IDs = [x.split("-")[0] for x in log_names]
    cols = ["Category ID","Category name","unix_time","Date (America/Toronto EDT)","Text"]

    # read 24hr logs for all IDs
    logs = [
        pd.read_csv(
            log_folder + "/" + l_name,
            names=cols,
            na_values=[" "],
            skiprows=1
        )
        for l_name in log_names if "android" in l_name
    ]
    
    cols = ["unix_time","Date (America/Toronto EDT)","id","note","Text"]

    logs.extend([
        pd.read_csv(
            log_folder + "/" + l_name,
            names=cols,
            na_values=[" "],
            skiprows=1
        )
        for l_name in log_names if "iphone" in l_name
    ])

    # generate start and end times for each log
    for i, log in enumerate(logs):
        log.dropna(subset=[log.columns[0]],inplace=True)
        if (not overwrite) and (os.path.exists(sections_folder + IDs[i] + ".csv")):
            print("Sections for " + IDs[i] + " already exists")
            continue
        else:
            print("Creating sections for " + IDs[i])

            # convert to datetime, fill missing and delete N
            try:
                logtimes = pd.to_datetime(log["unix_time"],unit='s',utc=True)
            except:
                logtimes = pd.to_datetime(log["unix_time"],utc=True)
            logtimes=logtimes.dt.tz_convert("Canada/Eastern").dt.tz_localize(None).dt.floor('S')
            # logtimes = logtimes.dropna()

            # get start and end times
            section_log=pd.DataFrame()
            # #start one min before
            # section_log["pre_start_dt"] = logtimes.groupby(logtimes.dt.date).first()-pd.Timedelta(minutes=1)
            # #end 7 min after start
            # section_log["pre_end_dt"] = section_log["pre_start_dt"]+pd.Timedelta(minutes=7)
            
            # #start one min before
            # section_log["post_start_dt"] = logtimes.groupby(logtimes.dt.date).nth(1)-pd.Timedelta(minutes=1)
            # #end 7 min after start
            # section_log["post_end_dt"] = section_log["post_start_dt"]+pd.Timedelta(minutes=7)
            
            # #start one min before
            # section_log["3hr_start_dt"] = logtimes.groupby(logtimes.dt.date).nth(1)-pd.Timedelta(minutes=1)
            # #end 7 min after start
            # section_log["3hr_end_dt"] = section_log["post_start_dt"]+pd.Timedelta(minutes=7)

            # section_log["3hr_end_dt"] = section_log["post_start_dt"]+pd.Timedelta(minutes=7)

            section_log["start"] = logtimes-pd.Timedelta(minutes=1)
            section_log["end"] = section_log["start"]+pd.Timedelta(minutes=7)

            combined_list = []
            days=0
           
            section_log['trial'] = list(map(lambda x,y: x+y,day_order,band_order))
                        


            # log["post_start_dt"] = log.apply(lambda row: row.Date + " " + row.post_start, axis=1)
            # log["post_end_dt"] = log.apply(lambda row: row.Date + " " + row.post_end, axis=1)
            # log["title"] = log.apply(lambda row: row.Band + "_" + row.Trial, axis=1)
            # logs[i] = log
            
            # pre = np.array([[prefix + suffix for prefix in ], log.pre_start_dt, log.pre_end_dt]).T
            # post = np.array(
            #     [["post_" + x for x in log.title], log.post_start_dt, log.post_end_dt]
            # ).T
            # sections = np.concatenate([pre, post], axis=0)

            # convert to dataframes and save
            df = section_log[["trial", "start", "end"]]
            df.to_csv(sections_folder + IDs[i] + ".csv", index=False)

def generate_sections_logfile(folder, datafolder, sections_folder, overwrite=False, IDs=[]):
    """Generate start and end time csvs from log files."""
    log_names = sorted(
        [x for x in os.listdir(log_folder) if "Diary log for 24hr test" in x]
    )
    if len(IDs) > 0:
        log_names = [x for x in log_names if x.split(" - ")[0] in IDs]
    else:
        IDs = [x.split(" - ")[0] for x in log_names]
    cols = [
        "Band",
        "Trial",
        "check_sig1",
        "Day",
        "Date",
        "Rem pod1",
        "Check_sig2",
        "pre_start",
        "pre_end",
        "Rem pod2",
        "Moisturizer",
        "moist_settle",
        "band_settle",
        "insert_pod",
        "check_sig3",
        "post_start",
        "post_end",
        "Application",
        "Moist Type",
    ]

    # read 24hr logs for all IDs
    logs = [
        pd.read_excel(
            log_folder + "/" + l_name,
            skiprows=[0, 8, 13, 18, 19, 20, 21],
            names=cols,
            na_values=[" "],
        )
        for l_name in log_names
    ]

    # generate start and end times for each log
    for i, log in enumerate(logs):
        if (not overwrite) and (os.path.exists(sections_folder + IDs[i] + ".csv")):
            print("Sections for " + IDs[i] + " already exists")
            continue
        else:
            print("Creating sections for " + IDs[i])

            # convert to datetime, fill missing and delete NA
            log["Date"] = log["Date"].dt.date.astype(str)
            log["Band"] = log["Band"].ffill().astype(str)
            log = log.fillna("")

            # get start and end times
            for time in ["pre_start", "pre_end", "post_start", "post_end"]:
                log[time] = log[time].astype(str)
            log["pre_start_dt"] = log.apply(
                lambda row: row.Date + " " + row.pre_start, axis=1
            )
            log["pre_end_dt"] = log.apply(
                lambda row: row.Date + " " + row.pre_end, axis=1
            )
            log["post_start_dt"] = log.apply(
                lambda row: row.Date + " " + row.post_start, axis=1
            )
            log["post_end_dt"] = log.apply(
                lambda row: row.Date + " " + row.post_end, axis=1
            )
            log["title"] = log.apply(lambda row: row.Band + "_" + row.Trial, axis=1)
            logs[i] = log

            pre = np.array(
                [["pre_" + x for x in log.title], log.pre_start_dt, log.pre_end_dt]
            ).T
            post = np.array(
                [["post_" + x for x in log.title], log.post_start_dt, log.post_end_dt]
            ).T
            sections = np.concatenate([pre, post], axis=0)

            # convert to dataframes and save
            df = pd.DataFrame(sections, columns=["trial", "start", "end"])
            df.to_csv(sections_folder + IDs[i] + ".csv", index=False)

    # Note: manually correct datetimes after saved (AM vs PM or past midnight of next day) if necessary


def multi_day_sections(IDs, start, end):
    sections = pd.DataFrame([])
    if type(start) == int or type(start) == float:
        sections["Trial"] = ["Day" + str(i) for i in range((end + 1 - start))]
        sections["Start"] = [f"2023-02-{day} 00:00:00" for day in range(start, end + 1)]
        sections["End"] = [f"2023-02-{day} 23:59:59" for day in range(start, end + 1)]
    else:
        days = np.ceil((end - start) / datetime.timedelta(days=1)).astype(int)
        sections["Trial"] = ["Day" + str(i) for i in range((days))]
        sections["Start"] = [
            datetime.datetime.strftime(
                (start.date() + datetime.timedelta(days=x)), "%Y-%m-%d"
            )
            + " 00:00:00"
            for x in range(days)
        ]
        sections["End"] = [
            datetime.datetime.strftime(
                (start.date() + datetime.timedelta(days=x)), "%Y-%m-%d"
            )
            + " 23:59:59"
            for x in range(days)
        ]
    list_sections = [(ID, sections) for ID in IDs]
    return list_sections


def get_start_end(start_time, end_time, buffer_start, buffer_end):
    try:
        start = datetime.datetime.strptime(start_time, "%Y-%m-%d %H:%M")
    except :
        try:
            start = datetime.datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
        except :
            print("\n")
            print(
                trial
                + " - "
                + str(start_time)
                + " does not match the formats %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S"
            )
            return 0, 0, 0, 0

    if end_time:
        try:
            end = datetime.datetime.strptime(end_time, "%Y-%m-%d %H:%M")
        except :
            try:
                end = datetime.datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
            except :
                print("\n")
                print(
                    trial
                    + " - "
                    + str(end_time)
                    + " does not match the formats %Y-%m-%d %H:%M or %Y-%m-%d %H:%M:%S"
                )
                return 0, 0, 0, 0
    else:
        end = start + datetime.timedelta(minutes=cfg.settings.len_ecg)

    # add buffer to start and end times to include more 5 minute files
    start_ = start - datetime.timedelta(minutes=buffer_start)
    end_ = end + datetime.timedelta(minutes=buffer_end)

    return start_, end_, start, end


# ---- RPEAK Functions ---
def get_rpeaks(ecg, garment="cb", preproc="True"):
    ecg = np.array([ecg[:, ch] for ch in range(3)])

    """Calculate rpeaks and quality using abr model."""
    stacked_ecg, sig_length = b_abr.stack_ecg(ecg)

    prediction, quality = b_abr.run_tf(
        stacked_ecg,
        model_path="./Externals/skiingen1_1_ABR_peakquality/rpeak-quality-model/pod-chest/sim/",
        preprocess_sig=preproc,  # ecg is raw and unfiltered
        clip_val=abr.clip_val[garment],
        # notch=False,
    )

    # FW post processing
    quality_pckt = b_abr.postprocess_quality(quality)
    idx, vals = b_abr.fw_postprocess_rpeaks(
        prediction,
        garment="cb",
        output_threshold=abr.output_threshold[garment],
    )
    rpeaks, delidx = b_abr.sw_postprocess_rpeaks(
        idx,
        vals,
        min_ref=abr.output_refractory_period[garment],
    )
    return rpeaks, quality_pckt


def load_seg(path, win_size=100 * 5 * 60):
    if not os.path.exists(path + "/seg_path/"):
        ts_interp, ecg_interp, gap_ts = pre.load_interp(path)
        seg_time, seg_ecg = segdata.segment_data(
            ts_interp, ecg_interp, window_size=win_size, fs=320
        )
        seg_path = create_folder(path, "/seg_path/")
        for i, (t, e) in enumerate(zip(seg_time, seg_ecg)):
            save_sig((t, e), seg_path, "/seg_interp_" + str(i))
        return seg_path
    else:
        return path + "/seg_path/"


def pool_rpeaks(path, load_win_size=100 * 5 * 60, pool_win_size=5 * 60, PCKT_LEN=24):
    """Use multiprocessing to run ABR.

    Args:
        path (str): path to save and load intermediate pickle files
        load_win_size (int, optional): size of segments (in SECONDS) to be saved and loaded in pickles. Defaults to 100*5*60 (100 x 5min).
        pool_win_size (int, optional): size of segement (in SECONDS) to be run through multiprocessing. Defaults to 5*60 (5min).
        PCKT_LEN (int, optional): length of ecg packets sent via ble, confidence values are 1 per packet. Defaults to 24.

    Returns:
       seg_rpeaks = list of TIMESTAMPS of rpeaks (not seperated per segment)
       seg_conf_pckt : list of confidence values, one element per segment, each element has size N/PCKL_LEN X 3 (channels)
       seg_conf_t: list of time arrays corresponding to confidence values, one element per segment, each element has size N/PCKL_LEN X 1
    """
    seg_rpeaks = []
    seg_conf_pckt = []
    seg_conf_t = []

    seg_path = load_seg(path, win_size=load_win_size)
    files = [x.replace(".txt", "") for x in sorted(os.listdir(seg_path))]
    for file in files:
        stime, secg = load_sig(seg_path, file)
        beg = datetime.datetime.now()
        tseg, minseg = segdata.segment_data(
            stime, secg, window_size=pool_win_size, fs=320
        )

        beg = datetime.datetime.now()
        with Pool() as pool:
            results = pool.map(
                partial(get_rpeaks, garment="cb", preproc="nomV"), minseg
            )

        print(
            f"abr segment runtime: {(datetime.datetime.now() - beg).total_seconds() / 60}"
        )
        beg = datetime.datetime.now()
        lens = [0] + [len(t) for t in tseg[:-1]]

        # -- Get time for each quality value (one per packet) --
        # split segmented time into pckts
        tpckts = [np.split(x, np.arange(PCKT_LEN, len(x), PCKT_LEN)) for x in tseg]
        # get only the first value per pckt
        first_tpckts = [[p[0] for p in pckt] for pckt in tpckts]

        for i, (rpeaks, quality_pckt) in enumerate(results):
            seg_rpeaks = seg_rpeaks + [tseg[i][x] for x in rpeaks]
            seg_conf_pckt.append(quality_pckt)
            seg_conf_t.append(first_tpckts[i])

    return seg_rpeaks, seg_conf_pckt, seg_conf_t


def rpeak_idx_frm_ts(rpeaks, ts_segs):
    rp_idx = []
    for ts in ts_segs:
        rp_idx.append(np.flatnonzero(np.isin(ts, rpeaks)))
    return rp_idx


# --- PERCENT USABLE FUNTIONS
def perc_usable(
    save_path, TIME_PER_PCKT=TIME_PER_PCKT, quality_thresh=0.03, freqs=["1H", "5min"]
):
    """Calculates percent and time usable from ABR quality values (confidence index).

    Args:
        save_path (_type_): path where quality values are saved.
        TIME_PER_PCKT (int, optional): length of ecg packets sent via ble, confidence values are 1 per packet. Defaults to 24.
        quality_thresh (int, optional): threshold below which quality is considered "noisy". Defaults to 0.03.
        freqs (list, optional): frequency at which to calculate percent usable values. Defaults to ["1H", "5min"].

    Returns:
        per_ch_perc: total percent usable for loaded data per channel (one value per channel)
        per_ch_time: total time usable (MINUTES) for loaded data per channel (one value per channel)
        dfs_perc: dataframes consisting of percent usable per specified frequencies, keys: frequencies
        dfs_time: dataframes consisting of time usable (MINUTES) per specified frequencies, keys: frequencies
    """
    trials = os.listdir(save_path)
    dfs = []
    for trial in trials:
        path = save_path + "/" + trial + "/"
        qual_t, qual = load_sig(path, "3c_conf_pckt")

        df = pd.concat(
            [pd.DataFrame(q > quality_thresh, index=t) for q, t in zip(qual, qual_t)],
            axis=0,
        )
        df.index = [datetime.datetime.fromtimestamp(t) for t in df.index]
        dfs.append(df)

    df_all = pd.concat(dfs)

    per_ch = df_all.sum()
    total_len = len(df_all)

    dfs_perc = {
        k: df_all.groupby(pd.Grouper(freq=k))
        .apply(lambda x: 100 * (x.sum() / len(x)))
        .dropna()
        .round(2)
        for k in freqs
    }
    dfs_time = {
        k: df_all.groupby(pd.Grouper(freq=k))
        .apply(lambda x: (x.sum() * TIME_PER_PCKT))
        .dropna()
        .round(2)
        for k in freqs
    }

    per_ch_perc = np.round(100 * per_ch / total_len, 2)
    per_ch_time = per_ch * TIME_PER_PCKT

    return per_ch_perc, per_ch_time, dfs_perc, dfs_time


def summarize(results_path, save_path, datapath, ID, start, end, get_perc_usable=False):
    trials = os.listdir(save_path)
    all_missing = []
    for trial in trials:
        path = save_path + "/" + trial + "/"
        all_missing.append(load_sig(path, "1a_missing"))

    all_missing = np.array(all_missing)
    all_missing = np.core.defchararray.replace(all_missing, " min", "")
    all_missing = np.core.defchararray.replace(all_missing, " ", "")
    all_missing = all_missing.astype(float)
    save_sig((all_missing), results_path + "/" + ID + "/pickle_files/", "totalmissing")

    values = np.sum(all_missing, axis=0)

    if get_perc_usable:
        per_ch_perc, per_ch_time, dfs_perc, dfs_time = perc_usable(save_path)
        save_sig(
            (per_ch_perc, dfs_perc),
            results_path + "/" + ID + "/pickle_files/",
            "perc_usable",
        )
        save_sig(
            (per_ch_time, dfs_time),
            results_path + "/" + ID + "/pickle_files/",
            "time_usable",
        )

        for ch in range(3):
            values = np.concatenate([values, [np.round(per_ch_time[ch] / 60, 2)]])

        for ch in range(3):
            values = np.concatenate([values, [np.round(per_ch_perc[ch], 2)]])

    columns = [
        "Total time (min): ",
        "Available Data Duration (min): ",
        "Missing Data Duration (min): ",
        "Missing ch1 (min): ",
        "Missing ch2 (min): ",
        "Missing ch3 (min): ",
        "Missing inside ch1 (min): ",
        "Missing inside ch2 (min): ",
        "Missing inside ch3 (min): ",
        "Time Usable ch1 (min): ",
        "Time Usable ch2 (min): ",
        "Time Usable ch3 (min): ",
        "% Usable ch1: ",
        "% Usable ch2: ",
        "% Usable ch3: ",
    ]

    summary = [x + str(np.round(y, 2)) + "\n" for x, y in zip(columns, values)]
    print("\n---- " + ID + " Summary ----")
    print("Start: " + str(start))
    print("End: " + str(end))
    print("".join(summary))

    if "1H" in dfs_perc:
        print("\n-- % Usable Per Hour --")
        print(dfs_perc["1H"])
        dfs_perc["1H"].to_csv(
            results_path + "/" + ID + "/" + ID + "_1hr_percusable.csv"
        )

    print("\n-- % Usable Per 5min --")
    if "5min" in dfs_perc:
        print(dfs_perc["5min"])
        dfs_perc["5min"].to_csv(
            results_path + "/" + ID + "/" + ID + "_5min_percusable.csv"
        )

    if "1H" in dfs_time:
        print("\n-- Time Usable Per Hour --")
        print(dfs_time["1H"])
        dfs_time["1H"].to_csv(
            results_path + "/" + ID + "/" + ID + "_1hr_timeusable.csv"
        )

    print("\n-- Time Usable Per 5min --")
    if "5min" in dfs_time:
        print(dfs_time["5min"])
        dfs_time["5min"].to_csv(
            results_path + "/" + ID + "/" + ID + "_5min_timeusable.csv"
        )

    with open(
        results_path + "/" + ID + " Summary.txt",
        "w",
    ) as f:
        f.write("Start: " + str(start))
        f.write("End: " + str(end))
        f.write("".join(summary))
        f.close()


# ---- METRICS Functions ----
def calc_freq_met_per_ch(seg_time, seg_ecg, metric_names, window_size, fs):
    """
    Calculate frequency based signal quality metrics per channel.

    Parameters
    ----------
    seg_time : list
        list of segmented timestamps per hour
    seg_ecg : np.array
        list of 3 channel ecg segmented per hour, each element is one hour,
        each element is an array Nx3 for 3 channels
    metric_names : list
        list of freq metrics to calculate
        List options: freqSQI, PSQI, iorSQI, basSQI
    window_size : int
        number of seconds (epoch length) to calculate metric on.
    fs : int
        sampling frequency.

    Returns
    -------
    out : dict
        -> channel {0, 1, 2}
        --->metric_name {metric_names}
        ------>list of metric output per window_size

    """
    num_channels = 3  # replacing hard coded values with number of channels variables
    out = {ch: {met: [] for met in metric_names} for ch in range(num_channels)}
    x_met = []
    # iterating over ecg segments and times
    for tecg, secg in zip(seg_time, seg_ecg):
        # get start sample points of regions where metric calculated
        x_met.extend(tecg[np.arange(0, len(tecg), fs * window_size)])
        for ch in range(num_channels):
            ecg_ch = secg[:, ch]  # iterate over channel
            splits = np.arange(
                window_size * fs, len(ecg_ch), window_size * fs
            )  # epochs
            seg_ecg_ch = np.split(ecg_ch, splits)  # split into epochs

            for (
                mname
            ) in metric_names:  # iterate over metrics --> calculate for each segment
                for seg in seg_ecg_ch:
                    out[ch][mname].append(
                        calc_freq_met.freqSQI_PSQI_iorSQI_basSQI(mname, seg, fs=fs)
                    )

    #     plt.plot(tecg, secg)
    # plt.scatter(x_met, 7000000 + 10**6 * np.array(out[0]["pSQI"]))
    return out, x_met


def calc_peak_met_per_ch(
    seg_time, seg_ecg, seg_rpeaks, metric_names, window_size, fs=320
):
    """
    Calculate peak SQI metrics per channel per hour.

    Parameters
    ----------
    seg_ecg : list
        list of 3 channel ecg segmented per hour, each element is one hour,
        each element is an array Nx3 for 3 channels
    seg_rpeaks : list
        list of rpeak indices segmented per hour, each element is one hour of rpeak indices
    metric_names : list
        list of metrics to be calculated. Possible options:
        - median_beat, dif_beat, rmse_beats, bl_noise_beats, rpeak2trough_amp
          SNR, SNR_rmse, avg_rpeak2peak_amp, std_rpeak2peak_amp, median_rpeak2peak_amp
          thresh_peaks
    fs : int
        sampling frequency.

    Returns
    -------
    out : dict
        dictionary of dictionary of metrics.
        -> channel {0, 1, 2}
        ---> metric_name {metric_names}
        ------> list of metrics per hour
        ---------> list of one metric per rpeak
    templates_ch : list
        list of templates per rpeak, segmented per hour.
    r_templ_ch : list
        list of rpeak indices (NOT timestamps), one set of rpeaks per hour.

    """
    num_channels = seg_ecg[0].shape[1]
    out = {ch: {met: [] for met in metric_names} for ch in range(num_channels)}
    x_met = {ch: [] for ch in range(num_channels)}
    templates_ch = {ch: [] for ch in range(num_channels)}
    r_templ_ch = {ch: [] for ch in range(num_channels)}

    # iterating over ecg segments and times
    for tecg, secg, srpks in zip(seg_time, seg_ecg, seg_rpeaks):
        if (len(secg) < window_size) or (len(srpks) == 0):
            for ch in range(num_channels):
                templates_ch[ch].extend([])
                r_templ_ch[ch].append([])
            continue

        # iterate through channel
        for ch in range(num_channels):
            # calculate templates and only save rpeaks with templates
            templates, r_temp = calc_peak_met.ecg_templates(
                data=secg[:, ch], rpeaks=srpks, sampling_rate=fs
            )
            templates_ch[ch].extend(templates)
            r_templ_ch[ch].append(r_temp)

            # split templates and rpeaks into windows of window_size (seconds)
            df = pd.DataFrame(templates, index=pd.to_datetime(tecg[r_temp], unit="s"))
            splits = [
                (frame.index.to_numpy(), frame.to_numpy()[:, :-1])
                for idx_0, frame in df.groupby(
                    by=pd.Grouper(freq=str(window_size) + "s")
                )
            ]

            # interate per split window
            for s_rp_ts, s_templ in splits:
                if len(s_rp_ts) == 0:
                    continue

                # iterate over metrics --> calculate for each segment
                for mname in metric_names:
                    if mname in ["median_beat", "dif_beat"]:
                        out[ch][mname].append(
                            calc_peak_met.peak_metrics(mname, s_rp_ts, s_templ, fs)
                        )
                    else:
                        out[ch][mname].extend(
                            calc_peak_met.peak_metrics(mname, s_rp_ts, s_templ, fs)
                        )

                # save the starting point of the window
                x_met[ch].append(s_rp_ts[0])

    return out, x_met, templates_ch, r_templ_ch[0]


if __name__ == "__main__":
    # ---- Settings and Folders ----
    config_filename = "./config/config_multiday_onesizedown.yml"
    # config_filename = "./config/config_segments.yml"
    with open(config_filename, "r") as ymlfile:
        cfg = Box(yaml.safe_load(ymlfile))

    # settings
    fs = cfg.settings.fs
    num_ch = cfg.settings.num_ch
    calc = cfg.settings.calc


    # folders
    folder = cfg.folders.folder
    datarootpath = folder + cfg.folders.datarootpath
    log_folder = folder + cfg.folders.log_folder
    results_path = create_folder(folder, cfg.folders.results_path)
    sections_folder = folder + cfg.folders.sections_folder

    #  ---- Log Files -----
    print("\nGenerating sections from log files..")
    # manually correct datetimes after saved (AM vs PM or past midnight of next day) if necessary
    if cfg.settings.read_sections:
        band_order = cfg.settings.band_order
        day_order = cfg.settings.day_order
        
        generate_sections_timestamp_app(folder, log_folder, sections_folder, band_order, day_order, IDs=cfg.settings.IDs, overwrite=False)

        sections_folder = create_folder(folder, cfg.folders.sections_folder)
        list_sections = [
            (file.replace(".csv", ""), pd.read_csv(sections_folder + file))
            for file in os.listdir(sections_folder)
        ]
        if cfg.settings.IDs != []:
            list_sections = [x for x in list_sections if x[0] in cfg.settings.IDs]
    elif cfg.settings.set_startend:
        sections_folder = create_folder(folder, cfg.folders.sections_folder)
        list_sections = multi_day_sections(
            cfg.settings.IDs, cfg.settings.start_day, cfg.settings.end_day
        )
    else:
        list_sections = []
        for ID in cfg.settings.IDs:
            datapath = datarootpath + "/" + ID + cfg.folders.datapath
            files = os.listdir(datapath + "/ch_1/")
            ts = [int(x.split("-")[-3]) for x in files]
            all_days = [datetime.datetime.fromtimestamp(x / 1000) for x in ts]
            # days = set(all_days)
            start_dt = min(all_days)
            end_dt = max(all_days)
            days = np.ceil((end_dt - start_dt) / datetime.timedelta(days=1)).astype(int)

            print((start_dt, end_dt))
            curr_section = multi_day_sections([ID], start_dt, end_dt)
            curr_section[0][1].loc[0, "Start"] = datetime.datetime.strftime(
                start_dt, "%Y-%m-%d %H:%M:%S"
            )
            curr_section[0][1].loc[days, "End"] = datetime.datetime.strftime(
                end_dt, "%Y-%m-%d %H:%M:%S"
            )
            list_sections = list_sections + curr_section

    # ---- ANALYSIS ----
    for ID, sections in list_sections:
        print("\n" + ID)

        # where bin files are saved
        datapath = datarootpath + "/" + ID + cfg.folders.datapath

        # where processed pickle files are saved
        save_path = create_folder(datarootpath, ID + cfg.folders.save_path)
        counter_path = create_folder(datapath, "/multiday_checkcounter/")

        # get sections and start time
        for trial, start_time, end_time in sections.values.tolist():
            # path to save processed pickle files per trial

            try:
                path = save_path + "/" + trial + "/"
            except:
                if np.isnan(trial):
                    continue
            # --- Get start and end times ----
            start_, end_, start, end = get_start_end(
                start_time, end_time, cfg.settings.buffer_start, cfg.settings.buffer_end
            )
            if start_ == 0:
                continue

            print("\n")
            print((ID, trial, str(start)))

            if (calc) or not (os.path.exists(path + "/1D_data_filt.txt")):
                # --- READ ----
                if 1:
                    if "del_ts" in cfg.settings:
                        del_ts = cfg.settings.del_ts[ID]
                    else:
                        del_ts = []
                    ts, ecg, missing = rdbin.read_bins(
                        datapath,
                        num_ch=num_ch,
                        fs=fs,
                        plot=False,
                        start=start_,
                        end=end_,
                        del_ts=del_ts,
                        counter_path="/multiday_checkcounter/",
                    )
                    if len(ts) == 0:
                        continue
                    elif (
                        len(ts[0]) < 1
                    ):  # missing data range (print handled in skiin parsers)
                        continue
                    # plt.figure(title)
                    # plt.plot(ts[0], np.array(ecg).T)

                    # --- Cut Data: only get data in the 5 min time range we want ----
                    if cfg.settings.cut_data:
                        dt = np.array(
                            [datetime.datetime.fromtimestamp(t) for t in ts[0]]
                        )
                        in_range = np.flatnonzero((dt > start) & (dt < end))

                        # ---- cut off a few seconds before and after for filtering ----
                        pre_cut = cfg.settings.pre_cut * fs
                        post_cut = cfg.settings.post_cut * fs

                        ts = [x[in_range][pre_cut:-post_cut] for x in ts]
                        ecg = [x[in_range][pre_cut:-post_cut] for x in ecg]

                        if len(ts[0])<1:
                            continue

                    # --- Save ----
                    save_sig((ts, ecg, []), path, "1_all_data")
                    save_sig((missing), path, "1a_missing")
                    print("\nPreprocessing ----")
                    pre.preprocess(
                        path, ts, ecg, gap_size=cfg.settings.gap_size, load=calc
                    )

                # ---- Calc Rpeaks and Qual ----
                if 1:
                    if not os.path.exists(path + "/2_seg_data.txt"):
                        ts_interp, ecg_interp, gap_ts = pre.load_interp(path)
                        seg_time, seg_ecg = segdata.seg_per_hr(ts_interp, ecg_interp)
                        save_sig((seg_time, seg_ecg), path, "2_seg_data")
                        print("saved seg")

                    if not os.path.exists(path + "/3c_conf_pckt.txt"):
                        print("Getting Rpeaks")
                        beg = datetime.datetime.now()
                        seg_rpeaks, seg_conf_pckt, seg_conf_t = pool_rpeaks(
                            path, load_win_size=100 * 5 * 60
                        )
                        save_sig(seg_rpeaks, path, "3a_rpeaks")
                        save_sig((seg_conf_t, seg_conf_pckt), path, "3c_conf_pckt")
                    else:
                        print("peaks already calculated")

            # ---- Metrics ----
            if 1:
                #
                if not os.path.exists(path + "/4_freq_metrics.txt"):
                    print("Calculating freq metrics...")
                    if not "seg_time" in locals():
                        seg_time, seg_ecg = load_sig(path, "2_seg_data")
                    freq_met, x_freq_met = calc_freq_met_per_ch(
                        seg_time,
                        seg_ecg,
                        cfg.settings.freq_sqis,
                        window_size=cfg.settings.freq_calc_win,
                        fs=fs,
                    )
                    save_sig(
                        (
                            freq_met,
                            x_freq_met,
                            cfg.settings.freq_sqis,
                            cfg.settings.freq_calc_win,
                        ),
                        path,
                        "4_freq_metrics",
                    )

                # ---- Calculate Templates and Peak Metrics ----
                if not os.path.exists(path + "/4_peak_metrics.txt"):
                    if not "seg_time" in locals():
                        seg_time, seg_ecg = load_sig(path, "2_seg_data")

                    # segment rpeaks per hour
                    if not os.path.exists(path + "/3b_segrpeaks.txt"):
                        rpeaks = load_sig(path, "3a_rpeaks")
                        seg_rpeaks = rpeak_idx_frm_ts(rpeaks, seg_time)
                        save_sig(seg_rpeaks, path, "3b_segrpeaks")
                    else:
                        seg_rpeaks = load_sig(path, "3b_segrpeaks")

                    print("Calculating peak metrics...")
                    (
                        peak_met,
                        x_peak_met,
                        seg_templates,
                        seg_r_temp,
                    ) = calc_peak_met_per_ch(
                        seg_time,
                        seg_ecg,
                        seg_rpeaks,
                        cfg.settings.peak_sqis,
                        cfg.settings.peak_calc_win,
                        fs=fs,
                    )
                    save_sig(
                        (
                            peak_met,
                            x_peak_met,
                            seg_templates,
                            seg_r_temp,
                            cfg.settings.peak_calc_win,
                        ),
                        path,
                        "4_peak_metrics",
                    )

            # ---- Plotting ----
            plot_folder = create_folder(results_path + "/" + ID + "/", "")
            plot_folder = create_folder(results_path + "/" + ID + "/" + trial + "/", "")

            if cfg.settings.plot_flag["segments"]:
                custom_plot.loadnplot_ecg_HR(
                    plot_folder,
                    path,
                    ID,
                    trial,
                    start_time,
                    start,
                    end,
                    plot_HR=True,
                    plot_RP=True,
                )

            if cfg.settings.plot_flag["5min_per_hour"]:
                seg_rpeaks = load_sig(path, "3b_segrpeaks")
                if os.path.exists(path + "/2_seg_filt_data.txt"):
                    print("Loading windowed filtered data..")
                    seg_filt_time, seg_filt_ecg = load_sig(path, "2_seg_filt_data")
                else:
                    print("Windowing filtered data...")
                    ts_filt, ecg_filt, _ = pre.load_filt(path)
                    seg_filt_time, seg_filt_ecg = segdata.seg_per_hr(ts_filt, ecg_filt)
                    save_sig((seg_filt_time, seg_filt_ecg), path, "2_seg_filt_data")
                custom_plot.plotecg_perhour_5minrow(
                    plot_folder, seg_filt_ecg, seg_filt_time, seg_rpeaks
                )

            if cfg.settings.plot_flag["metrics"]:
                freq_met, x_freq_met, _, _ = load_sig(path, "4_freq_metrics")
                peak_met, x_peak_met, seg_templates, seg_r_temp, _ = load_sig(
                    path, "4_peak_metrics"
                )
                if os.path.exists(path + "/2_seg_filt_data.txt"):
                    print("Loading windowed filtered data..")
                    seg_filt_time, _ = load_sig(path, "2_seg_filt_data")
                else:
                    print("Windowing filtered data...")
                    ts_filt, ecg_filt, _ = pre.load_filt(path)
                    seg_filt_time, seg_filt_ecg = segdata.seg_per_hr(ts_filt, ecg_filt)
                    save_sig((seg_filt_time, seg_filt_ecg), path, "2_seg_filt_data")
                x_peak_met = []
                for t, idx in zip(seg_filt_time, seg_r_temp):
                    x_peak_met = x_peak_met + list(t[idx])

                peak_mets_plotting = [
                    {
                        met: peak_met[ch][met]
                        for met in ["SNR_peak", "rpeak2trough_amp", "SNR_rmse"]
                    }
                    for ch in range(3)
                ]

                mets = [freq_met, freq_met, peak_mets_plotting, peak_mets_plotting]
                x_mets = [x_freq_met, x_freq_met, x_peak_met, x_peak_met]
                calc_wins = [
                    cfg.settings.freq_calc_win,
                    cfg.settings.freq_calc_win,
                    1 / fs
                    if cfg.settings.peak_calc_win == 0
                    else cfg.settings.peak_calc_win,
                    1 / fs
                    if cfg.settings.peak_calc_win == 0
                    else cfg.settings.peak_calc_win,
                ]
                fig_types = ["scatter", "box", "scatter", "box"]
                titles = [
                    f"Frequency Metrics - one metric per {cfg.settings.freq_calc_win}s",
                    "Frequency Metrics - summary box plots",
                    "Peak Metrics - one metric per peak",
                    "Peak Metrics - summary box plots",
                ]

                for x_met, met, calc_win, fig_type, title in zip(
                    x_mets, mets, calc_wins, fig_types, titles
                ):
                    fig = custom_plot.plot_metrics(
                        plot_folder,
                        met,
                        x_met,
                        cfg.settings.per_min,
                        calc_win,
                        fig_type=fig_type,
                        title=title,
                    )

        summarize(
            results_path,
            save_path,
            datapath,
            ID,
            start_dt,
            end_dt,
            get_perc_usable=True,
        )
