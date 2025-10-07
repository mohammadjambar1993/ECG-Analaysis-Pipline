# -*- coding: utf-8 -*-
"""
Created on Mon Oct 31 13:41:13 2022.

@author: Arezoo
"""
import scipy.signal as sg
import numpy as np

fs_ECG = 320

# parameters for highpass/lowpass/notch filter is as below:
bbh2, abh2 = sg.butter(2, 0.0402 / 160, btype="highpass")
bbl1, abl1 = sg.butter(1, 83.5 / 160, btype="lowpass")
bb, ab = sg.iirnotch(60, 10, fs_ECG)


def apply_filter(data, bb, ab):
    """Filter 'data' using coefficients bb and ab to data."""
    if np.sum(np.isnan(data)) == np.size(data):
        # if the whole data is missing, do not apply the filter
        Output_Signal1 = data
    else:
        # Padding to add 5 samples to the beginning and end of the data
        N_start = 5
        N_end = 5
        data1 = np.insert(data, np.size(data), (data[-1] * np.ones([1, N_end]))[0, :])
        data1 = np.insert(data1, 0, (data[0] * np.ones([1, N_start]))[0, :])

        # Output_Signal = sg.lfilter(bb, ab, data1)
        # apply te zero phase filter to the signal
        Output_Signal = sg.filtfilt(bb, ab, data1, padtype=None)

        # remove the added samples
        Output_Signal1 = Output_Signal[N_start:-N_end]

    return Output_Signal1


def filter_ecg(data):
    """Apply ECG filters to data."""
    notch = apply_filter(data, bb, ab)
    lp = apply_filter(notch, bbl1, abl1)
    hp = apply_filter(lp, bbh2, abh2)

    return hp
