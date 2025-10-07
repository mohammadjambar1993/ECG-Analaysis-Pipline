# -*- coding: utf-8 -*-
"""
Created on Fri Dec 16 08:53:27 2022

@author: glori
"""
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt


def read_timepoints(path, seconds=False):
    """Read specific timepoints from a csv or excel file."""
    if path.endswith(".csv"):
        df = pd.read_csv(path, header=[0])
    else:
        df = pd.read_excel(path, header=[0])
    df["datetime"] = df.apply(lambda row: row.Date + "-" + row.Start, axis=1)

    # convert to starts and ends
    starts = [datetime.datetime.strptime(t, "%Y-%b-%d-%I:%M%p") for t in df.datetime]
    dur = [datetime.timedelta(seconds=t) for t in df["Duration (s)"]]
    ends = np.array(starts) + np.array(dur)

    # for faster processing, convert to timestamp instead of datetime.datetime format
    if seconds:
        starts = [datetime.datetime.timestamp(x) for x in starts]
        ends = [datetime.datetime.timestamp(x) for x in ends]

    return starts, ends


def extract_timepoints(timestamps: np.array, data: np.array, starts, ends):
    """Extract data from specific timepoints."""
    assert data.shape[1] == 3, "ecg data shape must be Nx3"
    assert len(timestamps) == len(data[:, 0]), "timestamps and data do not match"
    time = []
    out = []

    for s, e in zip(starts, ends):
        seg = (timestamps > s) & (timestamps < e)
        time.append(timestamps[seg])
        if data is not None:
            out.append(data[seg, :])

    return time, out


def segment_data(timestamps, data, window_size, fs=320):
    """Split continuous data based on window size (seconds)."""
    nsamples = fs * window_size
    splits = np.arange(nsamples, len(timestamps), nsamples)
    timestamp_split = np.split(timestamps, splits)
    if data is not None:
        assert data.shape[1] == 3, "ecg data shape must be Nx3"
        data_split = np.vsplit(data, splits)
        return timestamp_split, data_split
    else:
        return timestamp_split, data


def seg_per_hr(timestamps, data):
    """Split continuous data per hour (seconds)."""
    hrs = np.array([datetime.datetime.fromtimestamp(t).hour for t in timestamps])
    splits = np.flatnonzero(~(hrs[1:] == hrs[:-1])) + 1
    timestamp_split = np.split(timestamps, splits)
    if data is not None:
        assert data.shape[1] == 3, "ecg data shape must be Nx3"
        data_split = np.vsplit(data, splits)
        return timestamp_split, data_split
    else:
        return timestamp_split, data


if __name__ == "__main__":
    # Set up typical data set
    fs = 320
    start = datetime.datetime.strptime("2022-dec-14-10:20AM", "%Y-%b-%d-%I:%M%p")
    timestamps = [start + datetime.timedelta(seconds=t) for t in np.arange(0, 5 * 60 + 1, 1 / fs)]
    data = [list(range(len(timestamps))) for i in range(3)]

    # read timepoints from an excel spreadsheet
    path = "./Example_data/points.xlsx"
    starts, ends = read_timepoints(path, seconds=True)

    # convert to integers for faster processing
    timestamps_s = [datetime.datetime.timestamp(t) for t in timestamps]

    # extract specific timepoints
    time, out = extract_timepoints(np.array(timestamps_s), np.array(data).T, starts, ends)
    plt.figure("Extract Specific timepoints")
    for t, x in zip(time, out):
        plt.plot(t, x)

    # split data and timestamps into windows
    time2, out2 = segment_data(timestamps_s, np.array(data).T, window_size=10)
    plt.figure("Plot windows")
    for t, x in zip(time2, out2):
        plt.plot(t, x)
