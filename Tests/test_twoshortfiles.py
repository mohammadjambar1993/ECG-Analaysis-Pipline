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
from types import SimpleNamespace

# imports for config file reading
import yaml
from box import Box
import shutil

# custom imports
import src.segment_data as segdata
import src.peak_metrics as calc_peak_met
import src.frequency_metrics as calc_freq_met

# import src.plots as custom_plot
# import src.filter_ecg as filter_ecg

from pathlib import Path
from dataclasses import dataclass

# insert submodule paths
sys.path.insert(0, "../Externals/skiingen1_1_ABR_peakquality/")
import Externals.skiingen1_1_ABR_peakquality.main_ABR as abr

del sys.path[0]

sys.path.insert(0, "../Externals/skiin_parsers/")
import Externals.skiin_parsers.read_csv as rdcsv
import Externals.skiin_parsers.preprocess as pre

del sys.path[0]

QUAL_NOISY_TH = -0.05


@dataclass
class trial_info:
    """Gets trial name, ID, garment and trial number from Path object.
    Edit for your specific file naming requirements."""

    def __init__(self, file_path):
        self.path = file_path
        self.trial_name = file_path.name.split("-")[0]
        self.ID = self.trial_name.split("_")[0]
        self.garment = self.trial_name.split("_")[1]
        self.num = self.trial_name.split("_")[2]


def run_load(function, path_to_save, args):
    """Check if file exists and then load values, otherwise run function to get values."""
    if os.path.exists(path_to_save):
        x = np.load(path_to_save, allow_pickle=True)
        if x.shape == ():
            x = x.item()
    else:
        x = function(*args)
        np.save(path_to_save, x)
    return x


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
    return rpeaks, prediction, quality_outs


def get_leadoff(data):
    """Generate lead off dictionary from data dictionary from read_csv.py

    Args:
        data (_type_): _description_

    Returns:
        _type_: _description_
    """
    lead_off = {}
    for ch in range(3):
        lead_off[ch] = {}
        for l_n, (l_name, orig_name) in enumerate(
            zip(
                ["glob_lead", "lead_p", "lead_n", "timestamp"],
                [
                    "ECG_L1/ACCY9",
                    "ECG_L2/ACCZ9",
                    "ECG_L3/ACCX10",
                    "ECG_TimeStamp/ACCX9",
                ],
            )
        ):
            lead_off[ch][l_name] = data[ch + 1][orig_name]
    return lead_off


def pipe(trial, save_path, cfg):
    """Read and process ecg files.

    Args:
        trial (trial_info): trial_info object with trial name, path etc
        save_path (pathlib.Path): path in which to save npy/pickle files of preprocessed values
        cfg (Simplenamespace): configuration settings

    Returns:
        ts_interp (np.array): n x 1 array of timestamps corresponding to values in ecg_interp
        ecg_interp (np.array): n x 3 array of nanfilled ecg in mV,
        ts_filt (np.array): n x 1 array of timestamps corresponding to values in ecg_filt,
        ecg_filt(np.array): n x 3 array of filtered ecg in mV,
        lead_off(dictionary of dictionary): {[channel][keys]} -  keys = ["glob_lead", "lead_p", "lead_n", "timestamp"]
        rpeaks (array-like): array of integers corresponding to rpeak locations in ts_filt
        prediction(np.array): n x 1 array of ABR model output (thresholding and postprocessing gives rpeaks)
        qual (np.array): n/24 x 3 array of quality output values (one per ecg packet per channel, higher is cleaner)
    """
    parser = rdcsv.parser_info()
    if not cfg.version == "default":
        parser.change_version(cfg.version)
    if cfg.version == "devtool":
        ts, ecg, data = run_load(
            rdcsv.parse_ecg, save_path / "1_all_data.npy", [str(trial.path), "", parser]
        )
    else:
        ts, ecg, data = run_load(
            rdcsv.parse_backend_ecg, save_path / "1_all_data.npy", [trial.path, parser]
        )

    lead_off = run_load(get_leadoff, save_path / "2_leadoff.npy", [data])

    # --- 2. Preproc & Filt ----
    print("\nPreprocessing...")
    pre.preprocess(str(save_path) + "/", ts, ecg, gap_size=30, load=True)
    ts_interp, ecg_interp, gap_ts = pre.load_interp(str(save_path) + "/")
    ts_filt, ecg_filt, gap_ts = pre.load_filt(str(save_path) + "/")

    input_ecg = [ecg_interp[:, ch] for ch in range(3)]
    rpeaks, prediction, qual = get_rpeaks(input_ecg, garment="cb", preproc="nomV")
    np.save(save_path / "3a_rpeaks.npy", rpeaks)
    np.save(save_path / "3b_quality.npy", qual)

    return ts_interp, ecg_interp, ts_filt, ecg_filt, lead_off, rpeaks, prediction, qual


def quick_plot(ts_interp, ecg_raw, ts_filt, ecg_filt, rpeaks, pred, qual, title=None):
    """Plot ECG (raw and filtered), rpeaks, quality and ABR model output using matplotlib

    Args:
        ts_interp (np.array): n x 1 array of timestamps corresponding to values in ecg_interp
        ecg_interp (np.array): n x 3 array of nanfilled ecg in mV,
        ts_filt (np.array): n x 1 array of timestamps corresponding to values in ecg_filt,
        ecg_filt(np.array): n x 3 array of filtered ecg in mV,
        rpeaks (array-like): array of integers corresponding to rpeak locations in ts_filt
        prediction(np.array): n x 1 array of ABR model output (thresholding and postprocessing gives rpeaks)
        qual (np.array): n/24 x 3 array of quality output values (one per ecg packet per channel, higher is cleaner)
        title (str, optional): title for matplotlib. Defaults to None.

    Returns:
        matplotlib.figure: matplotlib figure with subplots
    """
    nrows = 4
    raw_row = 0
    filt_row = 1
    rp_row = 2
    q_row = 3

    fig, axs = plt.subplots(nrows=nrows, sharex=True)
    pred_q_col = ["darkkhaki", "olive", "darkolivegreen"]
    true_q_col = ["rosybrown", "indianred", "darkred"]
    raw_qual_col = np.array(px.colors.sequential.Greys)[[2, 4, 6]]
    purples = ["cornflowerblue", "mediumslateblue", "darkslateblue"]

    dt_interp = np.array([datetime.datetime.fromtimestamp(x) for x in ts_interp])
    dt_filt = np.array([datetime.datetime.fromtimestamp(x) for x in ts_filt])
    dt_q = dt_filt[np.arange(ts_filt.size / 24).astype(int) * 24]
    for ch in range(3):
        axs[raw_row].plot(
            dt_interp,
            2 * ch + ecg_raw[:, ch] - np.mean(ecg_raw[:, ch]),
            linewidth=0.5,
            label=f"raw_ch{ch+1}",
            color=true_q_col[ch],
        )
        axs[filt_row].plot(
            dt_filt,
            2 * ch + ecg_filt[:, ch],
            linewidth=0.5,
            label=f"filt_ch{ch+1}",
            color=purples[ch],
        )
        axs[q_row].plot(
            dt_q,
            qual[:, ch],
            label=f"qual_ch{ch+1}",
            linewidth=0.5,
            color=pred_q_col[ch],
        )

    axs[rp_row].plot(dt_filt, pred, label="prediction", linewidth=0.5)
    axs[rp_row].scatter(
        dt_filt[rpeaks],
        np.ones(len(rpeaks)),
        label=f"pred_rpeaks",
        linewidth=0.5,
        color="pink",
    )

    axs[raw_row].set_ylabel("Raw ECG (mV)")
    axs[filt_row].set_ylabel("Filt ECG (mV)")
    axs[rp_row].set_ylabel("Rpeak")
    axs[rp_row].axhline(
        abr.output_threshold["cb"], linestyle="dashed", linewidth=0.5, color="red"
    )
    axs[q_row].set_ylabel("Quality")
    axs[q_row].set_yticks([abr.noisy_thresh, 1], ["Noisy", "Clean"])
    axs[q_row].axhline(
        abr.noisy_thresh, linestyle="dashed", linewidth=0.5, color="grey"
    )

    fig.suptitle(title)
    fig.legend()
    fig.show()
    return fig


def get_noisy_regions(noisy_mask):
    noisy_mask = np.array(noisy_mask)
    noisy_mask = noisy_mask.astype(int)
    changes = (~(noisy_mask[1:-1] == noisy_mask[2:])) | (
        ~(noisy_mask[1:-1] == noisy_mask[:-2])
    )
    changes = np.concatenate([[True], changes, [True]])
    noisy_regions = noisy_mask.astype(float)
    noisy_regions[noisy_regions == 0.0] = np.nan
    return changes, noisy_regions


def plotly_plot(
    ts_filt,
    filt,
    rpeaks,
    qual,
    ts_raw,
    lead_off,
    save_path=None,
    fig=None,
    option=1,
    opt_name="",
    title=None,
    real_time=False,
    col=1,
    ncols=1,
):
    """Plot raw ecg, filtered ecg, rpeaks and quality per trial
    option = 1 or 2 (sets of colors)
    if save_path is specified save one figure from this trial, otherwise return fig which can be used to plot two - 4 trials simultaneously
    set opt_name to trial_name the traces of each trial

    Args:
        ts_filt (np.array): nx1 array of timestamps that correspond to each sample in ecg
        filt (_type_): nx3 filtered ecg
        rpeaks (_type_): rpeak indices corresponding to sample number
        qual (_type_): n/24 x 3 array of quality output values (one per ecg packet per channel)
        ts_raw (_type_): n x 1 array of timestamps that correspond to the raw data
        lead_off (dictionary of dictionary): {[channel][keys]} -  keys = ["glob_lead", "lead_p", "lead_n", "timestamp"]
        save_path (pathlib.Path, optional): path to save figure, if None then don't save figure. Defaults to None.
        fig (plotly.graph_objects.Figure, optional): figure to which to add new traces, if none create figure. Defaults to None.
        option (int, optional): sets color map to use. Defaults to 1.
        opt_name (str, optional): prefix to all trace labels added. Defaults to "".
        title (_type_, optional): title to add to figure and to save if save_path is specified. Defaults to None.
        real_time (bool, optional): whether to use real timestamps or to plot relative time. Defaults to False.
        col (int, optional): column to plot traces in (can be 1 or 2 if plotting four trials simultaneously). Defaults to 1.
        ncols (int, optional): number of columns to create in figure (2 required for plotting four trials simultaneously). Defaults to 1.

    Returns:
        fig (plotly.graph_objects.Figure, optional): plotly figure with traces
    """
    if option == 1:
        filt_colors = np.array(px.colors.sequential.Blues)[[2, 4, 6]]
        qual_colors = np.array(px.colors.sequential.Greens)[[2, 4, 6]]
        lod_colors = np.array(px.colors.sequential.Teal)[[2, 4, 6]]
        rp_color = px.colors.sequential.Magenta[3]
    else:
        filt_colors = np.array(px.colors.sequential.Reds)[[2, 4, 6]]
        qual_colors = np.array(px.colors.sequential.Burg)[[2, 4, 6]]
        lod_colors = np.array(px.colors.sequential.YlOrRd)[[2, 4, 6]]
        rp_color = px.colors.sequential.Magenta[5]

    colors = np.concatenate([filt_colors, qual_colors])

    if real_time:
        dt_filt = np.array([datetime.datetime.fromtimestamp(x) for x in ts_filt])
        dt_raw = np.array([datetime.datetime.fromtimestamp(x) for x in ts_raw])
    else:
        dt_filt = ts_filt - ts_filt[0]
        dt_raw = ts_raw - ts_raw[0]

    df = pd.DataFrame(
        filt,
        index=dt_filt,
        columns=[
            f"{opt_name}Filt_ch1 (mV)",
            f"{opt_name}Filt_ch2 (mV)",
            f"{opt_name}Filt_ch3 (mV)",
        ],
    )
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                qual,
                index=dt_filt[np.arange(qual.shape[0]) * 24],
                columns=[
                    f"{opt_name}Qual_ch1",
                    f"{opt_name}Qual_ch2",
                    f"{opt_name}Qual_ch3",
                ],
            ),
        ],
        axis=1,
    )
    if fig is None:
        fig = make_subplots(
            rows=6,
            cols=ncols,
            shared_xaxes="all",
            shared_yaxes="rows",
            subplot_titles=[" ", " "] if ncols == 2 else None,
            horizontal_spacing=0.1 if ncols == 2 else None,
        )

    for row, col_name in enumerate(df.columns):
        fig.add_scatter(
            x=df.index[~df[col_name].isna()],
            y=df[col_name].dropna(),
            mode="lines",
            name=col_name,
            row=row + 1,
            col=col,
            line=dict(color=colors[row]),
            legendgroup=opt_name if opt_name != "" else None,
        )
        if "Qual" in col_name:
            fig.add_hline(
                y=QUAL_NOISY_TH,
                row=row + 1,
                col=col,
                line_width=0.5,
                line_dash="dash",
                line_color="darkgrey",
            )
        if opt_name != "":
            fig.update_yaxes(title=col_name.replace(opt_name, ""), row=row + 1, col=col)
        else:
            fig.update_yaxes(title=col_name, row=row + 1, col=col)

    fig.add_scatter(
        x=dt_filt[rpeaks],
        y=option * np.ones(len(rpeaks)),
        mode="markers",
        name=f"{opt_name}rpeaks",
        marker=dict(color=rp_color),
        row=1,
        col=col,
        legendgroup=opt_name if opt_name != "" else None,
    )

    for ch in range(3):
        changes, noisy_reg = get_noisy_regions(lead_off[ch]["glob_lead"])
        if not real_time:
            dt_lod = (
                np.array(lead_off[ch]["timestamp"]) / 1000
                - lead_off[ch]["timestamp"][0] / 1000
            )
        else:
            dt_lod = [
                datetime.datetime.fromtimestamp(x / 1000)
                for x in lead_off[ch]["timestamp"]
            ]
        fig.add_scatter(
            x=dt_lod[
                changes
            ],  # dt_raw[np.arange(len(changes)).astype(int) * 24][changes],
            y=option * noisy_reg + 2,
            mode="lines",
            name=f"{opt_name}lod_{ch+1}",
            row=ch + 1,
            col=col,
            line=dict(color=lod_colors[ch]),
            legendgroup=opt_name if opt_name != "" else None,
        )
    if real_time:
        fig.update_xaxes(title="Time", row=6)
    else:
        fig.update_xaxes(title="Time(s)", row=6)
    if save_path is not None:
        fig.update_layout(title=title)
        plot(fig, filename=str(save_path / (title + ".html")))
    return fig


def calc_perc_usable(qual, threshold=QUAL_NOISY_TH, num_noisy_ch=2, per_ch=False):
    """Calculate the percentage of usable signal based on quality values per sample from ABR model outputs.

    Args:
        qual (np.array): n/ecg_pckt length x 3 (ecg_pckt len = 24) quality values per channel (higher = clean, lower = noisy), use quality["conf_pckts"]
        threshold (float, optional): threshold below which quality values are noisy. Defaults to -0.5.
        num_noisy_ch (int, optional): number of noisy channels required for the total signal to be considered noisy. Defaults to 2.
        per_ch (bool, optional): whether to calculate percent usable per channel. Defaults to False.

    Returns:
        perc_usable_per_ch (np.array): one value of percent usable per channel over the entire signal
        perc_usable_total (float): percent usable over three channels
    """
    usable = qual > threshold  # above threshold is clean
    if per_ch:
        perc_usable_per_ch = 100 * np.sum(usable.astype(int), axis=0) / qual.shape[0]
        return perc_usable_per_ch
    else:
        usable_per_sample = np.sum(usable, axis=1) >= num_noisy_ch
        perc_usable_total = 100 * np.sum(usable_per_sample) / qual.shape[0]
        return perc_usable_total


def calc_windowed_perc_usable(
    ts_filt,
    qual,
    ts_qual=None,
    window="5s",
    threshold=QUAL_NOISY_TH,
    num_noisy_ch=2,
    per_ch=False,
):
    """Calculate percentage usable over specific windows in time

    Args:
        ts_qual (array-like): n x 1 array of timestamps corresponding to each sample in qual
        qual (np.array): n x 3 quality values per channel (higher = clean, lower = noisy), use quality["conf_pckts"]
        window (str, optional): time offset values from pandas library corresponding to window size. Defaults to "5s".
        threshold (float, optional): threshold below which quality values are noisy. Defaults to -0.5.
        num_noisy_ch (int, optional): number of noisy channels required for the total signal to be considered noisy. Defaults to 2.
        per_ch (bool, optional): whether to calculate percent usable per channel. Defaults to False.

    Returns:
        dataframe: index = start of each window, value = percentage usable (total or per channel depending on per_ch bool)
    """
    df = pd.DataFrame(qual)
    if ts_qual is None:
        ts_qual = np.array(ts_filt)[np.arange(len(qual)) * 24]
    df.index = [datetime.datetime.fromtimestamp(x) for x in ts_qual]

    win_perc_usable = df.groupby(by=pd.Grouper(freq=window)).apply(
        calc_perc_usable, threshold=threshold, num_noisy_ch=num_noisy_ch, per_ch=per_ch
    )
    win_perc_usable = pd.concat(
        [win_perc_usable, df.groupby(by=pd.Grouper(freq=window)).size()], axis=1
    )

    if per_ch:
        win_perc_usable.columns = ["ch1", "ch2", "ch3", "n_packets"]
    else:
        win_perc_usable.columns = ["total_usable", "n_packets"]
    return win_perc_usable


def write_perc_usable(save_path, trial, qual, ts_filt, save_csv=False, window="30s"):
    """Write Percent Usable info to summary txt."""
    with open(
        save_path / ("Summary_" + trial.trial_name + ".txt"),
        "w",
    ) as f:
        f.write(trial.trial_name)
        perc_use_per_ch = calc_perc_usable(qual["conf_pckt"], per_ch=True)
        f.write(f"\n\n%usable per ch: {perc_use_per_ch.round(2)}")

        win_perc_use_ch = calc_windowed_perc_usable(
            ts_filt, qual["conf_pckt"], window=window, per_ch=True
        )
        if save_csv:
            win_perc_use_ch.to_csv(
                save_path / ("win_use_per_ch-" + trial.trial_name + ".csv")
            )
        f.write(f"\n\n%usable per ch, window={window}:\n{win_perc_use_ch.round(2)}")

        perc_use_total = calc_perc_usable(qual["conf_pckt"])
        f.write(f"\n\n%usable total: {perc_use_total.round(2)}")

        win_perc_use_total = calc_windowed_perc_usable(
            ts_filt, qual["conf_pckt"], window=window
        )
        if save_csv:
            win_perc_use_total.to_csv(
                save_path / ("win_use_total-" + trial.trial_name + ".csv")
            )
        f.write(f"\n\n%usable total, window={window}:\n{win_perc_use_total}")
    return 1


if __name__ == "__main__":
    save_path = Path(
        r"G:\Shared drives\RD2 - TECHNOLOGY DEVELOPMENT - 2023\RD2.6 Motion Artefact\Data\40. XXS smaller electrodes\save_path"
    )
    cfg = SimpleNamespace(**{"version": "devtool"})

    paths = [
        Path(
            r"G:\Shared drives\RD2 - TECHNOLOGY DEVELOPMENT - 2023\RD2.6 Motion Artefact\Data\40. XXS smaller electrodes\ID1\ID1_norm_1-E1-5A-10-4B-91-A62023-07-05at14H28M07.csv"
        ),
        Path(
            r"G:\Shared drives\RD2 - TECHNOLOGY DEVELOPMENT - 2023\RD2.6 Motion Artefact\Data\40. XXS smaller electrodes\ID1\ID1_V3_1-F9-39-B0-B1-82-0A2023-07-05at14H27M28.csv"
        ),
    ]

    if 1:  # Example 1: Plot one trial from csv
        path = paths[0]
        trial = trial_info(path)
        (save_path / trial.trial_name).mkdir(exist_ok=True)
        (
            ts_interp,
            ecg_interp,
            ts_filt,
            ecg_filt,
            lead_off,
            rpeaks,
            prediction,
            qual,
        ) = pipe(trial, save_path / trial.trial_name, cfg)

        # fig = quick_plot(
        #     ts_interp,
        #     ecg_interp,
        #     ts_filt,
        #     ecg_filt,
        #     rpeaks,
        #     prediction,
        #     qual["conf_pckt"],
        #     title=trial.trial_name,
        # )

        fig = plotly_plot(
            ts_filt,
            ecg_filt,
            rpeaks,
            qual["conf_pckt"],
            ts_interp,
            lead_off,
            save_path=save_path / trial.trial_name,
            opt_name=trial.garment + "_",
            title=trial.trial_name,
        )

        print(trial.trial_name)
        perc_use_per_ch = calc_perc_usable(qual["conf_pckt"], per_ch=True)
        print(f"\n\n%usable per ch: {perc_use_per_ch.round(2)}")

        win_perc_use_ch = calc_windowed_perc_usable(
            ts_filt, qual["conf_pckt"], window="30s", per_ch=True
        )
        print(f"%usable per ch, window=30s:\n{win_perc_use_ch.round(2)}")

        perc_use_total = calc_perc_usable(qual["conf_pckt"])
        print(f"\n\n%usable total: {perc_use_total.round(2)}")

        win_perc_use_total = calc_windowed_perc_usable(
            ts_filt, qual["conf_pckt"], window="30s"
        )
        print(f"%usable total, window=30s:\n{win_perc_use_total}")

    if 1:  # Example 2: compare two trials with different garments
        fig = None
        trials = [trial_info(path) for path in paths]
        for p, trial in enumerate(trials):
            (save_path / trial.trial_name).mkdir(exist_ok=True)
            (
                ts_interp,
                ecg_interp,
                ts_filt,
                ecg_filt,
                lead_off,
                rpeaks,
                prediction,
                qual,
            ) = pipe(trial, save_path / trial.trial_name, cfg)

            fig = plotly_plot(
                ts_filt,
                ecg_filt,
                rpeaks,
                qual["conf_pckt"],
                ts_interp,
                lead_off,
                fig=fig,
                # save_path=save_path / trial.trial_name,
                option=p + 1,
                opt_name=trial.garment + "_",
                # title=trial.trial_name,
            )

        title = f"{trials[0].garment} vs {trials[1].garment}"
        fig.update_layout(title=title)
        plot(fig, filename=str(save_path / (title + ".html")))

    print("done")
