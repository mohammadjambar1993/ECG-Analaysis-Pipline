# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 08:19:02 2022

@author: Amit & Gordon
"""
# %% Libraries
# Common libs
import numpy as np
from sklearn.metrics import mean_squared_error

# %%Peak Metrics
def ecg_templates(data=None, rpeaks=None, sampling_rate=1000.0, before=0.2, after=0.4):
    """Extract heartbeat templates from an ECG signal, given a list of
    R-peak locations.

    Parameters
    ----------
    signal : array
        Input ECG signal.
    rpeaks : array
        R-peak location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    before : float, optional
        Window size to include before the R peak (seconds).
    after : int, optional
        Window size to include after the R peak (seconds).

    Returns
    -------
    templates : array
        Extracted heartbeat templates.
    rpeaks : array
        Corresponding R-peak location indices of the extracted heartbeat
        templates.

    """
    # check inputs
    if data is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peak locations.")

    if before < 0:
        raise ValueError("Please specify a non-negative 'before' value.")
    if after < 0:
        raise ValueError("Please specify a non-negative 'after' value.")

    # convert delimiters to samples
    before = int(before * sampling_rate)
    after = int(after * sampling_rate)

    R = np.sort(rpeaks)
    length = len(data)
    templates = []
    newR = []

    for r in R:
        a = r - before
        if a < 0:
            continue
        b = r + after
        if b > length:
            break
        templates.append(data[a:b])
        newR.append(r)

    templates = np.array(templates)
    newR = np.array(newR, dtype="int")

    return templates, newR  # ('templates', 'rpeaks')


def peak_metrics(peak_met_type: str, rpeaks: np.array, templates: np.array, fs: int):
    """
    Parameters
    ----------
    peak_met_type : str
        Type of peak metric to calculate. Must be from list of 'pre-defined':
        'SNR_peak', 'SNR_rmse', 'avg_p2p_amp','std_p2p_amp', 'median_p2p_amp','thresh_peaks', 
        'median_beat', 'dif_beat'.
    rpeaks : np.array
        List of R-peak indices.
    templates : np.array
        Beat templated from list of R-peaks, created by ecg_templates function.
    fs : int
        Sampling frequency.

    Returns
    -------

    peak_metric:
        Peak metric value calculated based on peak_met_type. A single value per list of beats \
            provided.
    """
    # TODO: add other output definitions if not separating them into individual functions

    pre_defined = [
        "SNR_peak",
        "SNR_rmse",
        "rpeak2trough_amp",
        "thresh_peaks",
        "median_beat",
        "dif_beat",
    ]

    template_transforms_defined = [
        "median_beat",
        "dif_beat",
        "rmse_beat",
        "bl_noise_beat",
        "rpeak2trough_amp",
    ]

    rw, cl = templates.shape  # rw=number of beats; cl=number of samples for each beat

    assert rw > 0, "no beat templates found"
    assert cl > 0.25 * fs, "templates are not long enough"
    assert (
        peak_met_type in pre_defined
    ), f"peak_met_type must be one of {pre_defined},\
                                            it is case sensative"

    if len(rpeaks) < 1:
        return []

    pk_point = 0.2 * fs  # Template R-Peak
    # TODO: Fix this baseline equation, this is not an accurate baseline
    # Estimated start of 'baseline', (0.4*0.2+0.2)s
    bl_start_point = int((0.4 * pk_point) + pk_point)
    # Estimated 'start' of p2p,+/-(0.3*0.2)s from peak
    test_st_pt = int(pk_point - (0.3 * pk_point))
    # Estimated 'end' of p2p, +/-(0.3*0.2)s from peak
    test_ed_pt = int(pk_point + (0.3 * pk_point))

    median_beat = np.zeros((1, cl))
    dif_beat = np.zeros((1, cl))
    rmse_beats = np.zeros((rw, 1))
    bl_noise_beats = np.zeros((rw, 1))
    rpeak2trough_amp = np.zeros((rw, 1))

    # --- Template type metrics ---
    if peak_met_type == "median_beat":
        peak_metric = median_beat_func(templates)

    if peak_met_type == "dif_beat":
        peak_metric = dif_beat_func(templates)

    # -- List of rpeaks type metric ---
    # this makes a list of peaks which checks to see what rpeaks exceed median beat rpeak amp*0.2(
    # this is a threshold value)
    if peak_met_type == "thresh_peaks":
        rpeak2trough_amp = peak2through_amp(templates, fs)
        median_beat = median_beat_func(templates)
        rmse_beat = rmse_per_beat(median_beat, templates, rw)
        peak_metric = [
            val
            for i, val in enumerate(rpeaks)
            if rmse_beat[i] <= (0.2 * np.median(rpeak2trough_amp))
        ]

    # --- One per rpeak type metric ---
    # This returns a the SNR for each peak based on the max point to the dif_beat baseline
    if peak_met_type == "SNR_peak":
        dif_beat = dif_beat_func(templates)
        peak_metric = [
            np.max(np.abs(templates[i, :][test_st_pt:test_ed_pt]))
            / np.mean(dif_beat[bl_start_point:])
            for i in range(rw)
        ]

    if peak_met_type == "SNR_rmse":
        median_beat = median_beat_func(templates)
        peak_metric = rmse_per_beat(median_beat, templates, rw)

    if peak_met_type == "rpeak2trough_amp":
        peak_metric = peak2through_amp(templates, fs)

    return peak_metric


def median_beat_func(templates):
    return np.median(templates, axis=0)


def dif_beat_func(templates):
    """Maximum difference per sample of all templates."""
    if templates.shape[0] == 1:
        return templates[0, :]  # only one sample no difference
    else:
        return np.max(templates, axis=0) - np.min(templates, axis=0)


def rmse_per_beat(median_beat, templates, rw):
    
    # ignore nans
    mask = ~np.isnan(median_beat)
    
    rmse_per_beat = [
        mean_squared_error(median_beat[mask], templates[i,mask], squared=False) for i in range(rw)
    ]

    return rmse_per_beat


def peak2through_amp(templates, fs):
    # Calculate peak to trough amp for each beat template
    r_peak_amp = templates[:, int(0.2 * fs)]
    r_trough_amp = np.min(templates[:, int(0.2 * fs) : int(0.33 * fs)], axis=1)
    rpeak2trough_amp = r_peak_amp - r_trough_amp

    return rpeak2trough_amp


def bl_noise_envelop(data):

    steps = 3
    env_amp = []

    for i in range(0, len(data) - steps, steps):
        temp = data[i : i + steps]
        env_amp.append(np.max(temp) - np.min(temp))

    return env_amp


#%% Test Section
if __name__ == "__main__":
    pass
