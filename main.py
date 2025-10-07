# -*- coding: utf-8 -*-
"""
Created on Thu Dec 15 16:58:38 2022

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

del sys.path[0]

sys.path.insert(0, "./Externals/skiin_parsers/")
import Externals.skiin_parsers.read_csv as rdcsv
import Externals.skiin_parsers.preprocess as pre

del sys.path[0]


def save_sig(sig, path, filename):
    if not os.path.isdir(path):
        os.makedirs(path)
    with open(path + filename + ".txt", "wb") as fp:  # Pickling
        pickle.dump(sig, fp)


def load_sig(path, filename):
    with open(path + filename + ".txt", "rb") as fp:
        sig = pickle.load(fp)
    return sig


def print_time():
    now = datetime.datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("Current Time =", current_time)


def get_rpeaks(ecg, garment="cb", preproc="True"):
    """Calculate rpeaks and quality using abr model."""
    stacked_ecg, sig_length = abr.stack_ecg(ecg)
    prediction, quality = abr.run_tf(
        stacked_ecg,
        model_path="./Externals/skiingen1_1_ABR_peakquality/rpeak-quality-model/pod-chest/sim/",
        preprocess_sig=preproc,  # ecg is raw and unfiltered
        clip_val=abr.clip_val[garment],
        # notch=False,
    )

    # FW post processing
    quality_outs = abr.postprocess_quality(quality)
    idx, vals = abr.fw_postprocess_rpeaks(
        prediction,
        garment="cb",
        output_threshold=abr.output_threshold[garment],
    )
    rpeaks, delidx = abr.sw_postprocess_rpeaks(
        idx,
        vals,
        min_ref=abr.output_refractory_period[garment],
    )
    return rpeaks, quality_outs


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
            splits = np.arange(window_size * fs, len(ecg_ch), window_size * fs)  # epochs
            seg_ecg_ch = np.split(ecg_ch, splits)  # split into epochs

            for mname in metric_names:  # iterate over metrics --> calculate for each segment
                for seg in seg_ecg_ch:
                    out[ch][mname].append(
                        calc_freq_met.freqSQI_PSQI_iorSQI_basSQI(mname, seg, fs=fs)
                    )

    #     plt.plot(tecg, secg)
    # plt.scatter(x_met, 7000000 + 10**6 * np.array(out[0]["pSQI"]))
    return out, x_met


def calc_peak_met_per_ch(seg_time, seg_ecg, seg_rpeaks, metric_names, window_size, fs=320):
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
                for idx_0, frame in df.groupby(by=pd.Grouper(freq=str(window_size) + "s"))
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


def tomV(ecg):
    """Convert from adc code to mV."""
    ecg = ecg * ((2 * 2.4) / 3.5) / 12800000 * 1000  # convert to mV
    ecg = ecg - 685.7142857142857  # baseline subtract
    return ecg


def missing_data(timestamps, fs=320, multiplier=1.1):
    """Find areas of data that are missing."""
    diffs = np.diff(timestamps)
    gaps = np.flatnonzero(diffs > 1 / fs * multiplier)
    missing = np.sum(diffs[gaps]) / 60
    total = np.sum(diffs) / 60
    percent = 100 * missing / total

    return missing, percent, total


# %%
if __name__ == "__main__":

    # ---- Order of operations performed on data: ----
    # 1. parse data and saved (parsing submodule)
    # 2. conversion to mV, filter using bandpass(0.5-40Hz) and notch (60 Hz) and save
    # 3. per hour segmentation of raw and filtered ECG and save
    # 4. rpeak and quality calculation using ABR (abr submodule) and save
    # 5. calculate frequency based SQI metrics and save
    # 6. calculate templates and peak based SQI metrics and save
    # 7. plot various signals/metrics
    # 8. check for amount of missing data and save

    # ---- Set up using Config files ----
    config_filename = "./config/config.yml"
    with open(config_filename, "r") as ymlfile:
        cfg = Box(yaml.safe_load(ymlfile))

    # assigning values using config files
    datapath = cfg.settings.datapath
    datapath = cfg.settings.datapath
    path = cfg.settings.path
    fs = cfg.settings.fs
    version = cfg.settings.version
    plot_flags = cfg.settings.plot_flags
    check_missing_flag = cfg.settings.check_missing_flag
    per_min = cfg.settings.per_min
    freq_metrics_list = cfg.settings.freq_sqis
    freq_calc_win = cfg.settings.freq_calc_win
    peak_metrics_list = cfg.settings.peak_sqis
    peak_calc_win = cfg.settings.peak_calc_win

    # make results directory
    if not os.path.exists(path):
        os.makedirs(path)

    # copying current configuration to the output results path
    # shutil.copyfile(config_filename, path + "/experiment_config.yml")

    # ---- 1. Parsing (submodule) ----
    if os.path.exists(path + "/1_all_data.txt"):
        print("Loading parsed data...")
        ts, ecg, data = load_sig(path, "1_all_data")
    else:
        print("Parsing...")
        parser = rdcsv.parser_info()
        if not version == "default":
            parser.change_version(version)
        ts, ecg, data = rdcsv.parse_backend_ecg(datapath, parser)
        save_sig((ts, ecg, data), path, "1_all_data")

    # --- 2. Preproc & Filt ----
    print("Preprocessing...")
    pre.preprocess(path, ts, ecg, gap_size=30, load=True)
    ts_interp, ecg_interp, gap_ts = pre.load_interp(path)
    ts_filt, ecg_filt, gap_ts = pre.load_filt(path)

    # ---- 3. Segment Data (per hour) ----
    if os.path.exists(path + "/2_seg_data.txt"):
        print("Loading windowed data...")
        seg_time, seg_ecg = load_sig(path, "2_seg_data")
    else:
        print("Windowing mV data...")
        seg_time, seg_ecg = segdata.seg_per_hr(ts_interp, ecg_interp)
        save_sig((seg_time, seg_ecg), path, "2_seg_data")

    if os.path.exists(path + "/2_seg_filt_data.txt"):
        print("Loading windowed filtered data..")
        seg_filt_time, seg_filt_ecg = load_sig(path, "2_seg_filt_data")
    else:
        print("Windowing filtered data...")
        seg_filt_time, seg_filt_ecg = segdata.seg_per_hr(ts_filt, ecg_filt)
        save_sig((seg_filt_time, seg_filt_ecg), path, "2_seg_filt_data")

    # ---- 4. Calculate rpeaks and quality (submodule) ----
    if os.path.exists(path + "/3_rpeaks_qual.txt"):
        print("Loading Rpeaks..")
        seg_rpeaks, seg_qual = load_sig(path, "3_rpeaks_qual")
    else:
        print("Calculating rpeaks...")
        seg_rpeaks = []
        seg_qual = []
        for secg in seg_ecg:
            input_ecg = [secg[:, ch] for ch in range(3)]
            rpeaks, qual = get_rpeaks(input_ecg, garment="cb", preproc="nomV")
            seg_rpeaks.append(rpeaks)
            seg_qual.append(qual)
        save_sig((seg_rpeaks, seg_qual), path, "3_rpeaks_qual")

    # ---- 5. Calculate freq SQI metrics ----
    if os.path.exists(path + "/4_freq_metrics.txt"):
        print("Loading freq metrics...")
        freq_met, x_freq_met, freq_metrics_list, calc_win = load_sig(path, "4_freq_metrics")
    else:
        print("Calculating freq metrics...")
        freq_met, x_freq_met = calc_freq_met_per_ch(
            seg_time, seg_ecg, freq_metrics_list, window_size=freq_calc_win, fs=fs
        )
        save_sig((freq_met, x_freq_met, freq_metrics_list, freq_calc_win), path, "4_freq_metrics")

    # ---- 6. Calculate Templates and Peak Metrics ----
    if os.path.exists(path + "/4_peak_metrics.txt"):
        print("Loading peak metrics...")
        peak_met, x_peak_met, seg_templates, seg_r_temp, peak_calc_win = load_sig(
            path, "4_peak_metrics"
        )
    else:
        print("Calculating peak metrics...")
        peak_met, x_peak_met, seg_templates, seg_r_temp = calc_peak_met_per_ch(
            seg_time, seg_ecg, seg_rpeaks, peak_metrics_list, peak_calc_win, fs=fs
        )
        save_sig(
            (peak_met, x_peak_met, seg_templates, seg_r_temp, peak_calc_win),
            path,
            "4_peak_metrics",
        )

    # ---- 7. Plotting ----
    if plot_flags["ecg"]:  # Plot ECG
        print("Plot ECG")
        custom_plot.plotecg_perhour_5minrow(
            path, seg_filt_ecg[1:], seg_filt_time[1:], seg_rpeaks[1:]
        )

    # ---- Plot freq metrics ----

    if plot_flags["freq"]:  # Plot Freq Metrics
        print("Plot freq metrics")
        # Plot freq metrics over time
        fig = custom_plot.plot_metrics(
            path,
            freq_met,
            x_freq_met,
            per_min,
            freq_calc_win,
            fig_type="scatter",
            title=f"Frequency Metrics - one metric per {freq_calc_win}s",
        )

        # Plot freq metrics summary
        fig = custom_plot.plot_metrics(
            path,
            freq_met,
            x_freq_met,
            per_min,
            freq_calc_win,
            fig_type="box",
            title="Frequency Metrics - summary box plots",
        )

        #     res_summary = [pd.DataFrame(freq_met[ch]).describe().T for ch in range(3)]
        #     for ch in range(3):
        #         res_summary[ch]["chan"] = ch + 1
        #     res_summary = pd.concat(res_summary)

    # ---- Plot peak metrics ----
    if plot_flags["peak_mets"]:
        print("Plot peak metrics")
        peak_mets_plotting = [
            {met: peak_met[ch][met] for met in ["SNR_peak", "rpeak2trough_amp", "SNR_rmse"]}
            for ch in range(3)
        ]

        # Plot peak metrics over time
        ts_rpeaks = np.concatenate([ts[idx] for ts, idx in zip(seg_time, seg_r_temp)])
        fig = custom_plot.plot_metrics(
            path,
            peak_mets_plotting,
            ts_rpeaks,
            per_min,
            1 / fs if peak_calc_win == 0 else peak_calc_win,
            fig_type="scatter",
            title="Peak Metrics - one metric per peak",
        )

        # Plot peak metrics summary
        fig = custom_plot.plot_metrics(
            path,
            peak_mets_plotting,
            ts_rpeaks,
            per_min,
            1 / fs if peak_calc_win == 0 else peak_calc_win,
            fig_type="box",
            title="Peak Metrics - summary box plots",
        )

    if plot_flags["template"]:  # --- Plotting Templates ----
        print("Plot templates")
        win = 30  # window size to average in seconds
        custom_plot.plot_bestworst_templates(
            path + "/plots/", seg_time, seg_r_temp, seg_templates, win=win
        )

    # --- 8. check for missing data ---
    if check_missing_flag:  # ---- Check for missing data ----
        print("Check missing data")
        summary_missing = []
        for time in seg_time:
            hour = datetime.datetime.fromtimestamp(time[0]).strftime("%I:00 %p")
            missing, percent, total = missing_data(time)
            summary_missing.append(
                [hour, np.round(missing, 3), np.round(percent, 3), np.round(total, 3)]
            )

        missing, percent, total = missing_data(ts_interp)
        summary_missing.append(
            ["Total", np.round(missing, 3), np.round(percent, 3), np.round(total, 3)]
        )
        summary_missing = pd.DataFrame(
            summary_missing,
            columns=["Hour", "Missing (minutes)", "Percent", "Total Time (Minutes)"],
        )
        summary_missing.to_csv(path + "/missing_data.csv")
