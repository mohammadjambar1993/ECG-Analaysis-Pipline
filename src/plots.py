# -*- coding: utf-8 -*-
"""
Created on Tue Dec 27 18:17:16 2022.

@author: glori
"""
import os
import pandas as pd
import plotly.express as px
from plotly.offline import plot
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import datetime
import numpy as np
import pickle
import sys

sys.path.insert(0, "./Externals/skiin_parsers/")
import Externals.skiin_parsers.preprocess as pre

del sys.path[0]


def save_sig(sig, path, filename):
    if not os.path.isdir(path):
        os.makedirs(path)
    with open(path + filename + ".txt", "wb") as fp:  # Pickling
        pickle.dump(sig, fp)


def make_df(ts, ecg, channels=["Ch1", "Ch2", "Ch3"]):
    """Make df from timestamps and ecg for plotting."""
    diffs = np.diff(ts)
    gaps = np.flatnonzero(diffs > 2 / 320) + 1
    ts_gap = ts[gaps] + 1 / 320

    dt = [datetime.datetime.fromtimestamp(t_) for t_ in ts]
    df = pd.DataFrame(ecg, index=dt, columns=channels)
    df_gaps = pd.DataFrame(
        np.full((len(ts_gap), 3), np.nan), index=ts_gap, columns=df.columns
    )
    df = pd.concat([df, df_gaps])
    for i, ch in enumerate(channels[1:]):
        df[ch] = df[ch] + (i + 1) * 2
    return df


def load_sig(path, filename):
    with open(path + filename + ".txt", "rb") as fp:
        sig = pickle.load(fp)
    return sig


def share_axes(fig, rows, cols, share="rows"):
    """Set plotly figure to share y-axis."""
    # get ncols and nrows
    nrows = len(set(rows))
    ncols = len(set(cols))
    if share == "rows":
        # get the first yaxis per row
        yaxis = ["y" + str(x) for x in np.arange(1, nrows * ncols, ncols)]
        yaxis[0] = "y"

        # set the yaxis in each row to match the first one
        for r in range(nrows):
            fig.update_yaxes(matches=yaxis[r], row=r + 1)
    elif share == cols:
        # get the first yaxis per row
        xaxis = ["x" + str(x) for x in np.arange(1, nrows * ncols, nrows)]
        xaxis[0] = "x"

        # set the yaxis in each row to match the first one
        for c in range(ncols):
            fig.update_yaxes(matches=xaxis[c], col=c + 1)
    return fig


def plotecg_full(
    path,
    ecg,
    time,
    rpeaks,
    channels=["ecg_1", "ecg_2", "ecg_3"],
    lead_off=[],
    median=False,
    protocol=None,
    title="",
    raw_ecg=[],
):
    df = pd.DataFrame(
        ecg, index=[datetime.datetime.fromtimestamp(t) for t in time], columns=channels
    )
    df.index.name = "Time (s)"
    df.index = [(t - df.index[0]).total_seconds() for t in df.index]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        shared_yaxes=True,
        specs=[[{"secondary_y": True}] for x in range(3)],
    )

    fig_filt = px.line(
        df,
        x=df.index,
        y=df.columns,
        facet_row="variable",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.add_traces(
        fig_filt.data,
        rows=list(range(1, 4)),
        cols=1,
        secondary_ys=[False for x in range(len(fig_filt.data))],
    )

    if len(raw_ecg) > 0:
        raw_ecg = raw_ecg - np.median(raw_ecg, axis=0)
        df = pd.DataFrame(
            raw_ecg,
            index=[datetime.datetime.fromtimestamp(t) for t in time],
            columns=["raw_" + x for x in channels],
        )
        df.index = [(t - df.index[0]).total_seconds() for t in df.index]
        df.index.name = "Time (s)"

        fig2 = px.line(
            df,
            x=df.index,
            y=df.columns,
            facet_row="variable",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        for trace in fig2.data:
            trace.visible = "legendonly"
            # trace.line = dict(dash="dash")
            trace.opacity = 0.5
            row = int(trace.name.split("_")[-1])
            fig.add_trace(trace, row=row, col=1, secondary_y=False)

    lead_colors = [
        px.colors.sequential.Greens[2:],
        px.colors.sequential.Oranges[2:],
        px.colors.sequential.Purples[2:],
    ]
    if lead_off != []:
        time_0 = datetime.datetime.fromtimestamp(time[0])
        for ch in lead_off:
            for l_n, l_name in enumerate(["glob_lead", "lead_p", "lead_n"]):
                l = lead_off[ch][l_name]
                # l_ts = np.arange(len(l)) * 24
                l_dt = [
                    datetime.datetime.fromtimestamp(x / 1000)
                    for x in lead_off[ch]["timestamp"]
                ]
                l_ts = [(t - time_0).total_seconds() for t in l_dt]
                fig.add_scatter(
                    x=l_ts,
                    y=1 + np.array(l) * 0.2 * l_n,
                    mode="lines",
                    line=dict(color=lead_colors[ch][l_n]),
                    row=ch + 1,
                    col=1,
                    secondary_y=True,
                    name="ch" + str(ch + 1) + "_" + l_name + "_off",
                )

    fig.add_trace(
        go.Scatter(
            x=df.index[rpeaks],
            y=2 * np.ones(len(rpeaks)),
            mode="markers",
            name="Rpeaks",
            marker=dict(color="dimgray"),
        ),
        row=len(channels),
        col=1,
        secondary_y=False,
    )
    if protocol is not None:
        for i, activity in enumerate(protocol.activity):
            start = protocol.loc[i].start
            stop = protocol.loc[i].end

            fig.add_vrect(
                x0=start,
                x1=stop,
                annotation_text=activity,
                fillcolor=px.colors.qualitative.Alphabet[i],
                opacity=0.1,
                line_width=0,
            )

    if title == "":
        date = datetime.datetime.fromtimestamp(time[0])
        title = "ECG - Date = " + str(date.date()) + ", Hour = " + str(date.hour)
    fig.update_layout(title=title, height=800, width=1000)
    for ch in range(3):
        fig.update_yaxes(title=f"ECG{ch+1}(mV)", range=[-2.25, 3.25], row=ch + 1, col=1)
        fig.update_yaxes(title=f"Lead Off {ch+1}", row=ch + 1, col=1, secondary_y=True)
    if not os.path.exists(path):
        os.makedirs(path)
    plot(fig, filename=path + "/" + title + ".html")


def loadnplot_ecg_HR(
    results_path, path, ID, trial, start_time, start, end, plot_HR=False, plot_RP=True
):
    """Load segments of ecg and rpeak timestamps from pickle files, calculate HR and plot."""
    ts, ecg, _ = load_sig(path, "1_all_data")
    ts_filt, ecg_filt, _ = pre.load_filt(path)
    df_filt = make_df(ts_filt, ecg_filt, channels=["Ch1", "Ch2", "Ch3"])
    rpeaks = load_sig(path, "3a_rpeaks")

    if 0:
        mV = pre.tomV(np.array(ecg).T)
        mV[mV == 0] = np.nan
        df_raw = make_df(
            ts[0], mV, channels=["raw_" + x for x in ["Ch1", "Ch2", "Ch3"]]
        )
    else:
        df_raw = pd.DataFrame([])

    df = pd.concat([df_filt, df_raw], axis=1).dropna()

    df["rpeaks"] = False

    for rp in rpeaks:
        df.loc[df.index.isin([rp]), "rpeaks"] = True
    rpeak_dt = df[df["rpeaks"] == True].index

    # HR = 60 / np.diff(df[df["rpeaks"]==True].index)
    if np.sum(df["rpeaks"])==0:
        HR = np.nan
        HR_t = np.nan
        HR_df = pd.DataFrame()
        moving_avg = []
        print("No Rpeaks Detected for HR!")


    else:
        HR = 60000/df[df["rpeaks"]==True].index.to_series().diff().astype('timedelta64[ms]').astype(float)
        HR_t = df[df["rpeaks"]==True].index[1:]
        HR_df = pd.DataFrame(
            HR,
            index=HR_t, #[datetime.datetime.fromtimestamp(t) for t in ts_filt[rpeaks][1:]],
            columns=["HR"],
        ).dropna()
        moving_avg = HR_df.groupby(by=pd.Grouper(freq="10s")).mean(numeric_only=True)
        print(("Max: ", moving_avg.max(), "Min: ", moving_avg.min()))

    # Resample to make plotting faster
    try:
        df = df.groupby(by=pd.Grouper(freq="4.6875ms")).mean()
    except:
        df.index = pd.to_datetime(df.index)
        df = df.groupby(by=pd.Grouper(freq="4.6875ms")).mean()

    # df = df.asfreq("4.6875ms").dropna()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        shared_yaxes=False,
        row_width=[0.2, 0.8],
        horizontal_spacing=0.02,
    )
    fig.add_traces(
        px.line(
            df[["Ch1", "Ch2", "Ch3"]],
            color_discrete_sequence=px.colors.qualitative.Set2,
        ).data,
        rows=1,
        cols=1,
    )
    fig.for_each_trace(
        lambda trace: trace.update(visible="legendonly") if "raw" in trace.name else (),
    )
    if plot_RP and (len(rpeak_dt) > 0):
        fig.add_scatter(
            x=rpeak_dt,
            y=-1 * np.ones(len(rpeak_dt)),
            mode="markers",
            name="Rpeaks",
            row=1,
            col=1,
            marker_color="grey",
        )

    if plot_HR and (len(moving_avg) > 0):
        fig.add_scatter(
            x=moving_avg.index,
            y=moving_avg["HR"],
            name="HR_10s",
            mode="lines+markers",
            marker_color=px.colors.qualitative.Set2[3],
            line_color=px.colors.qualitative.Set2[3],
            row=2,
            col=1,
        )

    print("Plotting dataframe of length: " + str(len(df)))
    title = ID + " - " + trial + " - " + start_time
    fig.update_layout(title=title)
    fig.update_yaxes(title="ECG (mV)", range=[-2.25, 7.25], row=1)
    fig.update_yaxes(title="HR (bpm)", row=2)
    fig.update_xaxes(showticklabels=True, range=[start, end])
    plot(fig, filename=results_path + "/" + ID + "_" + trial + ".html")


def plotecg_perhour_5minrow(
    path,
    seg_ecg,
    seg_time,
    seg_rpeaks=[],
    channels=["ecg_1", "ecg_2", "ecg_3"],
    per_row="5min",
    peak_cols=[0],
    median=False,
):
    """
    Plot ecg per hour, split rows into 5 minute segments.

    Parameters
    ----------
    path : str
        path to folder to save results in.
    seg_ecg : list
        list of ecg segmented per hour (each elem = 1hr and is NxM (for M channels)).
    seg_time : list
        list of timestamps segmented per hour (each elem = 1hr, Nx1).
    seg_rpeaks : list, optional
        list of rpeak indices segmented per hour (each elem = 1hr). The default is [].
    channels : list, optional
        list of channel names to be used
    per_row : str, optional
        - duration of time per row
        - see https://pandas.pydata.org/docs/user_guide/timeseries.html#timeseries-offset-aliases).
        The default is "5min".

    Returns
    -------
    None.

    """
    if seg_rpeaks is None:
        seg_rpeaks = [[0] for i in range(len(seg_time))]
    channels = np.array(channels)
    for hr, secg, tecg in zip(range(len(seg_ecg)), seg_ecg, seg_time):
        # create dataframe per hour and reset time ever 5min so x-axis can be shared
        df = pd.DataFrame(secg, columns=channels)
        df["timestamp"] = [datetime.datetime.fromtimestamp(x) for x in tecg]
        df["min"] = df["timestamp"].dt.floor(freq=per_row).dt.minute.astype(int)
        df["Time (s)"] = (
            df.timestamp - df.timestamp.dt.floor(freq=per_row)
        ).dt.total_seconds()

        # ensure the channels are centered on zero per row
        if median:
            df[channels] = df.groupby(by="min", group_keys=False)[channels].apply(
                lambda x: x - np.nanmedian(x, axis=0)
            )

        # plot ECG
        fig = px.line(
            df,
            x="Time (s)",
            y=channels,
            facet_row="min",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )

        # ---- Plot peaks ----
        if hr < len(seg_rpeaks):
            # get rpeaks if they exist for this hour
            rpeaks = seg_rpeaks[hr]
            # rpeaks = np.delete(rpeaks, rpeaks < 0)
            if len(rpeaks) > 0:
                # get dataframe of peaks only
                df_p = df.iloc[rpeaks]

                # plot one trace per row
                # used go.scatter per row because px fails when:
                # there isn't at least one peak per 5min segment,
                show = True
                for r, m in enumerate(sorted(set(df["min"]))):
                    df_m = df_p[df_p["min"] == m]
                    if len(df_m) > 0:
                        for p in channels[peak_cols]:
                            fig.add_trace(
                                go.Scatter(
                                    x=df_m["Time (s)"],
                                    y=df_m[p],
                                    mode="markers",
                                    marker=dict(color="blue"),
                                    name=p + "_peaks",
                                    legendgroup=p + "_peaks",
                                    showlegend=show,
                                ),
                                # For px graphs:
                                # - top row = total_rows
                                # - second row = total_rows - 1
                                # - second from bottom row = 2
                                # - bottom row = 1
                                row=len(set(df["min"])) - r,
                                col=1,
                            )
                        show = False

        # add titles/labels and save fig
        date = datetime.datetime.fromtimestamp(tecg[0])
        title = "ECG - Date = " + str(date.date()) + ", Hour = " + str(date.hour)
        fig.update_layout(
            title=title, height=len(set(df["min"])) * 2000 / 12, width=1000
        )
        fig.update_yaxes(title="ECG (mV)", range=[-2.25, 3.25])
        if not os.path.exists(path + "/ecg_plots/"):
            os.makedirs(path + "/ecg_plots/")
        plot(fig, filename=path + "/ecg_plots/" + title + ".html")


def plot_metrics(
    path, metric, x_metric, per_min, calc_win, fig_type="scatter", title=""
):
    """
    Plot freq metric summary for different window sizes (per minute) in minutes.

    Parameters
    ----------
    path :folder to save fig in
        DESCRIPTION.
    freq_met : list
        list of numpy arrays with freq metrics
        each element is calculated for one segment of data
        rows = metric per calc_win.
        cols = metric name
    x_freq_met : arr
        list of timepoints per metric calculated (step = calc_win).
    per_min : int
        window size in minutes to summarize freq metric data.
    calc_win : int
        step size of freq metric calcs.
    fig_type : str
        scatter -> plot the metrics over time
        box -> plot summaries

    Returns
    -------
    plotly figure.

    """
    res = pd.DataFrame([])
    num_wins = 0
    for ch in range(1, 4):
        df = pd.DataFrame(metric[ch - 1])
        df.index = [datetime.datetime.fromtimestamp(t) for t in x_metric]
        df["Chan"] = ch
        for roll_win in per_min:
            win_mean = df.groupby(by=pd.Grouper(freq=str(roll_win) + "min")).mean()
            if len(win_mean > 0) and (ch == 1):
                num_wins += 1
            win_mean["win"] = roll_win
            res = pd.concat([res, win_mean])

    res = res.dropna()
    res.Chan = res.Chan.astype(int)
    if fig_type == "scatter":
        fig = px.scatter(
            res,
            x=res.index,
            y=[c for c in res.columns if c not in ["win", "Chan"]],
            facet_row="Chan",
            facet_col="win",
            labels={"x": "Time", "y": "Metric per Ch"},
        )
        if title == "":
            title = "Frequency Metrics - Windows (minutes) = " + str(per_min)

    elif fig_type == "box":
        res = pd.melt(
            res,
            id_vars=["win", "Chan"],
            value_vars=[c for c in res.columns if c not in ["win", "Chan"]],
            var_name="Metric",
            value_name="Value",
        )
        fig = px.box(
            res,
            y="Value",
            color="Chan",
            facet_row="Metric",
            facet_col="win",
            points="all",
            labels={"x": "Chan", "y": "Metric"},
        )
        if num_wins > 1:
            fig = share_axes(fig, set(res.Metric), set(res.win))
        if title == "":
            title = "Summary - Frequency Metrics - Windows (minutes) = " + str(per_min)

    fig.update_layout(title=title)
    plot(fig, filename=path + title + ".html")
    return res


def plot_bestworst_templates(
    path, seg_time, seg_r_temp, seg_templates, win, template_win=(-0.2, 0.4), fs=320
):
    """
    Plot average representative templates per hour.

    Parameters
    ----------
    path : str
        folder to save figure in.
    seg_time : list
        list of timestamps segmented per hour.
    seg_r_temp : list
        list of rpeak values from template calculation segmented per hour.
    seg_templates : list
        list of template arrays from template calculation segmented per hour.
        one row per rpeak
        columns = -0.2, 0.4 around rpeak
    win : int
        average templated every "win" in seconds.

    Returns
    -------
    None.

    """
    # ---- Get best, worst and avg(median) templates ----
    best = {val: {ch: [] for ch in range(3)} for val in ["mean", "std"]}
    worst = {val: {ch: [] for ch in range(3)} for val in ["mean", "std"]}
    avg = {val: {ch: [] for ch in range(3)} for val in ["mean", "std"]}
    for ch in range(3):
        # convert rpeak indices to timestamps
        seg_rpeaks_ts = [ts[idx] for ts, idx in zip(seg_time, seg_r_temp)]
        for temp, rtemp in zip(seg_templates[ch], seg_rpeaks_ts):
            if not hasattr(rtemp, "__len__"):
                continue
            if len(rtemp) < 5:
                continue

            # use dataframes to get mean and std of each win of time
            df = pd.DataFrame(temp)
            df.index = pd.to_datetime(rtemp, unit="s")
            std = df.groupby(pd.Grouper(freq=f"{win}s")).std()
            avg_std = np.nanmean(std.values, axis=1)
            mean = df.groupby(pd.Grouper(freq=f"{win}s")).mean()

            # best -> lowest std, worst -> highest std, median -> median std
            best["mean"][ch].append(mean.iloc[np.argmin(avg_std), :].values)
            worst["mean"][ch].append(mean.iloc[np.argmax(avg_std), :].values)
            avg["mean"][ch].append(
                mean.iloc[np.argsort(avg_std)[len(avg_std) // 2], :].values
            )

            best["std"][ch].append(std.iloc[np.argmin(avg_std), :].values)
            worst["std"][ch].append(std.iloc[np.argmax(avg_std), :].values)
            avg["std"][ch].append(
                std.iloc[np.argsort(avg_std)[len(avg_std) // 2], :].values
            )

    # ---- Plotting ----

    # hours for y axis labels
    hours = [
        datetime.datetime.fromtimestamp(t[0]).strftime("%I:00 %p") for t in seg_time
    ]

    # define x values to plot to overlay templates on top of each other
    x = np.arange(template_win[0], template_win[1], 1 / fs)[:-1]

    subtitles = (
        ["Best Ch" + str(ch + 1) for ch in range(3)]
        + ["Median Ch" + str(ch + 1) for ch in range(3)]
        + ["Worst Ch" + str(ch + 1) for ch in range(3)]
    )
    color = ["red", "green", "blue"]
    fig = make_subplots(
        rows=len(hours),
        cols=9,
        shared_xaxes="all",
        shared_yaxes="all",
        vertical_spacing=0.015,
        horizontal_spacing=0.015,
        subplot_titles=subtitles,
    )

    for ch in range(3):
        show = True
        for bw, all_temp in enumerate([best, avg, worst]):
            for row, hr, mean, std in zip(
                range(len(hours)), hours, all_temp["mean"][ch], all_temp["std"][ch]
            ):
                mean = mean - np.median(mean)
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=mean,
                        mode="lines",
                        showlegend=show,
                        line=dict(color=color[ch]),
                        legendgroup="mean",
                        name="Mean - Ch" + str(ch + 1),
                    ),
                    row=row + 1,
                    col=ch + 1 + bw * 3,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=mean - std,
                        mode="lines",
                        opacity=0.5,
                        showlegend=False,
                        legendgroup="std",
                        name="Ch" + str(ch + 1),
                        line=dict(color=color[ch], dash="dash"),
                    ),
                    row=row + 1,
                    col=ch + 1 + bw * 3,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=mean + std,
                        mode="lines",
                        opacity=0.5,
                        fill="tonexty",
                        showlegend=show,
                        legendgroup="std",
                        name="Std - Ch" + str(ch + 1),
                        line=dict(
                            color=color[ch],
                            dash="dash",
                        ),
                    ),
                    row=row + 1,
                    col=ch + 1 + bw * 3,
                )
                show = False
                fig.update_yaxes(range=[-4.2, 4.2], title=hr, row=row + 1, col=1)
    fig.update_xaxes(title="Time(s)", row=len(hours) - 1)
    fig.update_xaxes(showticklabels=True)
    title = f"Templates - averaged over {win}s - Best, Median, and Worst per hour"
    fig.update_layout(title=title, height=len(seg_time) * 4000 / 24, width=2000)
    plot(fig, filename=path + title + ".html")


# %%
if __name__ == "__main__":
    datapath = r"G:\Shared drives\RD2 - TECHNOLOGY DEVELOPMENT - 2022\RD2.3. Datascience\ECG\AFib_detection_project\All_data\SKiin_24h_data\data_9Nov"
    path = "./Example_results/"
    seg_time, seg_ecg = load_sig(path, "2_seg_data")
    # seg_filt_time, seg_filt_ecg = load_sig(path, "2_seg_filt_data")
    seg_rpeaks, _ = load_sig(path, "3_rpeaks_qual")
    peak_met, x_peak_met, seg_templates, seg_r_temp, peak_calc_win = load_sig(
        path, "4_peak_metrics"
    )

    peak_mets_plotting = [
        {met: peak_met[ch][met] for met in ["SNR_peak", "rpeak2trough_amp", "SNR_rmse"]}
        for ch in range(3)
    ]

    # Plot peak metrics over time
    per_min = np.array([0.5, 10, 60])
    fs = 320
    peak_calc_win = 30
    ts_rpeaks = np.concatenate([ts[idx] for ts, idx in zip(seg_time, seg_r_temp)])

    fig = plot_metrics(
        path,
        peak_mets_plotting,
        ts_rpeaks,
        per_min,
        1 / fs if peak_calc_win == 0 else peak_calc_win,
        fig_type="scatter",
        title="Peak Metrics - one metric per peak",
    )
    # plot_bestworst_templates(path + "/plots/", seg_time[:3], seg_r_temp, seg_templates, win=30)
    # plotecg_perhour_5minrow(path, seg_filt_ecg[1:], seg_filt_time[1:], seg_rpeaks[1:])
