# -*- coding: utf-8 -*-
"""
Created on Fri Jan 20 10:05:20 2023

@author: glori
"""
import numpy as np
import datetime
import pandas as pd
import sys
import pickle
import os
import yaml
from box import Box

sys.path.insert(0, "./Externals/skiin_parsers/")
import Externals.skiin_parsers.read_csv as rdcsv
import Externals.skiin_parsers.preprocess as pre

del sys.path[0]


def load_sig(path, filename):
    with open(path + filename + ".txt", "rb") as fp:
        sig = pickle.load(fp)
    return sig


def sum_times(ts, gap_min=2, fs=320):
    """
    Get total time of timestamp array, ignore gaps larger than gap_min.

    Parameters
    ----------
    ts : arr-like
        list of timestamps with sampling freq ts.
    gap_min : int, optional
        min number of samples to count as a "gap" (do not sum gaps). The default is 2.
    fs : int, optional
        sampling frequency. The default is 320.

    Returns
    -------
    total : float
        sum of the total time without gaps

    """
    gaps = np.flatnonzero(np.diff(ts) > gap_min / fs + 1)
    sum_gaps = np.sum(ts[gaps + 1] - ts[gaps])
    total = ts[-1] - ts[0]

    return total - sum_gaps


def percent_above(ts, qual, threshold, fs=320, above=True):
    """Calculate percentage of signal above a threshold."""
    if above:
        above = qual > threshold
    else:
        above = qual < threshold
    above_t = ts[above]
    if len(above_t) >= 2:
        sum_above = sum_times(above_t)
    else:
        return 0, 0
    sum_total = sum_times(ts)
    percent_above = 100 * sum_above / sum_total
    return sum_above / 60, percent_above


def missing_data(timestamps, fs=320, multiplier=1.1):
    """Sum time of data that is missing."""
    diffs = np.diff(timestamps)
    gaps = np.flatnonzero(diffs > 1 / fs * multiplier)
    missing = np.sum(diffs[gaps]) / 60
    total = np.sum(diffs) / 60
    percent = 100 * missing / total

    return total, missing, percent


def lw_sig_qual(ECG, fs, rpeak):
    """
    Get LW signal quality per rpeak for segment of ecg.

    Parameters
    ----------
    ECG : arr
        single channel of filtered ecg.
    fs : int
        sampling frequency.
    rpeak : list
        list of indices of rpeak location.

    Returns
    -------
    qual_cls : list
        list of 1 and 0 corresponding to rpeak indices, 1 if good, 0 if not good rpeak.
    perc_good_qual
        perentage of rpeaks that have good quality.

    """
    # hpf = 0.5
    # lpf = 40

    # b_bs, a_bs = signal.butter(2, [59/(fs/2), 61/(fs/2)], 'bandstop')
    # b_hp, a_hp = signal.butter(2, hpf/(fs/2), 'highpass')
    # b_lp, a_lp = signal.butter(2, lpf/(fs/2), 'lowpass')

    # data_bs = signal.filtfilt(b_bs, a_bs, ECG)
    # data_lp = signal.filtfilt(b_lp, a_lp, data_bs)
    # ECG = signal.filtfilt(b_hp, a_hp, data_lp)
    # rpeaks, _ = rpeak_detection(ECG, fs)
    if len(rpeak) < 1:
        return 0, 0
    else:

        ECG = norm_amp(ECG)  # normalize amplitude
        dECG = abs(np.diff(ECG))  # Derivative
        Bndry = int(fs * 0.1)  # QRS boundary
        qual_cls = np.ones(len(ECG))  # Quality class, 0=bad, 1=good

        for ii in range(len(rpeak) - 1):
            if rpeak[ii + 1] - Bndry <= rpeak[ii] + Bndry:
                qual_cls[rpeak[ii] : rpeak[ii + 1]] = 0
                continue
            elif rpeak[ii] - Bndry < 1 or rpeak[ii + 1] + Bndry > len(dECG):
                qual_cls[rpeak[ii] : rpeak[ii + 1]] = 1
                continue
            max_QRS_amp = max((dECG[rpeak[ii] + Bndry : rpeak[ii + 1] - Bndry]))
            max_left_amp = max((dECG[rpeak[ii] - Bndry : rpeak[ii] + Bndry]))
            max_right_amp = max((dECG[rpeak[ii + 1] - Bndry : rpeak[ii + 1] + Bndry]))
            # RR = rpeak[ii+1] - rpeak[ii]
            # HR = 60 * fs / RR
            if (
                max_QRS_amp <= 0.5 * max_left_amp and max_QRS_amp <= 0.5 * max_right_amp
            ):  # and HR < 250 and HR > 35:
                qual_cls[rpeak[ii] : rpeak[ii + 1]] = 1
            else:
                qual_cls[rpeak[ii] : rpeak[ii + 1]] = 0

        qual_cls = np.array(qual_cls)
        perc_good_qual = (len(qual_cls[np.where(qual_cls == 1)]) / len(qual_cls)) * 100

        return qual_cls, perc_good_qual


# Amplitude normalization
def norm_amp(signal):
    """Normalize a signal."""
    normalized_signal = np.array(signal) / max(abs(signal))

    return normalized_signal


def summarize_lw_qual(seg_filt_ecg, seg_rpeaks, fs=320):
    """Summarize light weight quality per rpeak."""
    lw = np.array(
        [
            [lw_sig_qual(ecg[:, ch], fs, rpeak)[1] for ch in range(3)]
            for ecg, rpeak in zip(seg_filt_ecg, seg_rpeaks)
        ]
    )
    df = pd.DataFrame(lw.astype(float).round(2), columns=["% Good Rpeaks" for i in range(3)])
    # df = pd.concat([df, df.describe()])
    # df.loc["sum"] = df.sum()
    return df


def summarize_missing(
    seg_time,
    ts_interp,
    chans=[f"Ch{c}" for c in range(1, 4)],
    qual_thresh=0.03,
):
    """Summarize missing data."""
    # ---- Calculate missing data per hour----
    time_summary = [missing_data(time) for time in seg_time]
    hours = [datetime.datetime.fromtimestamp(time[0]).strftime("%I:00 %p") for time in seg_time]
    miss_cols = [
        "Total Time (Minutes)",
        "Missing (minutes)",
        "% Missing",
    ]
    df = pd.DataFrame(
        time_summary,
        columns=miss_cols,
    )
    df.insert(0, "Hour", hours)

    # get mean etc.
    # df = pd.concat([df, df.describe()])
    missing_out = missing_data(ts_interp)
    # df.loc["sum", miss_cols] = missing_out
    sums = missing_out

    # calculate signal time (time of available signal)
    df["Signal Time(Minutes)"] = df["Total Time (Minutes)"].astype(float) - df[
        "Missing (minutes)"
    ].astype(float)

    df[df.columns[1:]] = df[df.columns[1:]].astype(float).round(3)

    return df, sums


def summarize_usable(
    seg_time,
    seg_conf,
    chans=[f"Ch{c}" for c in range(1, 4)],
    qual_thresh=0.03,
):
    """Summarize usable % of available signal."""
    # ---- Calculate % usable ----
    usable = np.array(
        [
            np.array([percent_above(time, qual[:, ch], qual_thresh) for ch in range(3)]).flatten()
            for time, qual in zip(seg_time, seg_conf)
        ]
    )
    t_cols = [f"{ch} - Usable Time (ABR)" for ch in chans]
    perc_cols = [f"{ch} - % Usable (ABR)" for ch in chans]
    usable_cols = np.array([t_cols, perc_cols]).T.flatten()

    df = pd.DataFrame(usable, columns=usable_cols)
    t_idx = df.index
    # df = pd.concat([df, df.describe()])
    # df.loc["sum"] = df.loc[t_idx].sum()
    df = df.astype(float).round(3)
    df = df[perc_cols + t_cols]
    return df


if __name__ == "__main__":

    config_filename = "./config/config.yml"
    with open(config_filename, "r") as ymlfile:
        cfg = Box(yaml.safe_load(ymlfile))

    # assigning values using config files
    datafolder = cfg.settings.datafolder
    res_path = cfg.settings.path
    IDs = cfg.settings.IDs
    dates = cfg.settings.dates
    fs = cfg.settings.fs
    version = cfg.settings.version
    plot_flags = cfg.settings.plot_flags
    check_missing_flag = cfg.settings.check_missing_flag
    freq_metrics_list = cfg.settings.freq_sqis
    freq_calc_win = cfg.settings.freq_calc_win
    peak_metrics_list = cfg.settings.peak_sqis
    peak_calc_win = cfg.settings.peak_calc_win

    sum_path = datafolder + "/Summaries/"
    if not os.path.exists(sum_path):
        os.makedirs(sum_path)
    datapaths = [datafolder + "/" + ID + "/" + date + "/" for ID in IDs for date in dates]

    for ID in IDs:
        df_IDs = []
        sums_IDs = []
        for date in dates:
            datapath = datafolder + "/" + ID + "/" + date + "/"
            # for datapath in datapaths[5:6]:
            ID_date = datapath.split("/")[-3] + "_" + datapath.split("/")[-2]
            print(datapath.split("/")[-3] + "_" + datapath.split("/")[-2])
            path = datapath + res_path

            try:
                ts_interp, _, gap_ts = pre.load_interp(path)
                seg_time, _ = load_sig(path, "2_seg_filt_data")
                seg_time, seg_filt_ecg = load_sig(path, "2_seg_filt_data")
                seg_rpeaks, seg_qual = load_sig(path, "3_rpeaks_qual")
                seg_conf = [q["conf"] for q in seg_qual]
                print("missing")
                df1, sums = summarize_missing(seg_time, ts_interp)
                print("usable")
                df2 = summarize_usable(seg_time, seg_conf)
                print("lw")
                df3 = summarize_lw_qual(seg_filt_ecg, seg_rpeaks, fs=320)

                df = pd.concat([df1, df2, df3], axis=1)
                df["date"] = date
                df_IDs.append(df)
                sums_IDs.append(sums)
                df.to_csv(sum_path + "/Summary_" + ID_date + ".csv")
            except FileNotFoundError:
                continue

        print("total:", sum([x[0] for x in sums_IDs]))
        print("missing:", sum([x[1] for x in sums_IDs]))
        df_IDs2 = pd.concat(df_IDs, axis=0).reset_index(drop=True)
        # sums = np.sum(np.array(sums_IDs).T, axis=0)
        # print(ID, sums)
        # idx = df_IDs2.index
        # desc = df_IDs2.describe()
        # desc["date"] = np.nan
        # desc["Hour"] = np.nan
        # desc = desc[df_IDs2.columns]
        # # df8 = df_IDs2[df.columns[~df.columns.isin(["Hour","date"])]]
        # df5 = pd.concat([df_IDs2, desc])
        # df_IDs2.loc["sums"] = df_IDs2.loc[idx].sum()
        # df_IDs2.loc["sums", df1.columns] = sums

        df_IDs2.to_csv(sum_path + "/Summary_" + ID + ".csv")
