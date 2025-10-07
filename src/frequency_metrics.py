# -*- coding: utf-8 -*-
"""
Calculate frequency metrics from a segment of ecg.

Created on Mon Dec 19 08:21:22 2022

@author: Amit
"""

# Libraries
import numpy as np
from scipy import signal
from scipy.integrate import simpson
from scipy.stats import kurtosis


def freqSQI_PSQI_iorSQI_basSQI(freq_met_type: str, ecg: np.array, fs: int, win: int = 5) -> float:
    """
    Calculate different frequency metrics.

    Parameters
    ----------
    freq_met_type : str
        name of desired metric.
    ecg : np.array
        single channel of ecg.
    fs : int
        sampling frequency.
    win : int, optional
        window size to calculate PSDs using, must be <= length ecg. The default is 5 (seconds).

    Returns
    -------
    metric
        single metric per ecg segment.

    """
    pre_defined = ["FreqSNR", "pSQI", "iorSQI", "basSQI"]
    # freq_snr = 0
    win = fs * int(5)  # window size in sec
    if len(ecg) <= win:
        return np.nan
    assert fs > 200, "fs is two low for this function"
    assert (
        freq_met_type in pre_defined
    ), f"freq_met_type must be one of {pre_defined}, it is case sensative"

    freqs, psd = signal.welch(ecg, fs, nperseg=win)

    # Frequency resolution
    freq_res = freqs[1] - freqs[0]

    if freq_met_type == "FreqSNR":
        # Freq SNR , 5-20 in band, 0-fs/2 outband...old(?) metric comparing ECG complex power to total power of signal
        low1, high1 = 5, 20
        low2, high2 = 0, fs / 2

        # Find intersecting values in frequency vector
        idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
        idx_2 = np.logical_and(freqs >= low2, freqs <= high2)

        # Compute the absolute power by approximating the area under the curve
        power1 = simpson(psd[idx_1], dx=freq_res)
        power2 = simpson(psd[idx_2], dx=freq_res)

        return power1 / power2

    elif freq_met_type == "pSQI":
        # pSQI, 5-15 inband, 5-40 outband, new(?) metric comparing QRS peak specifically to rest of ECG complex power
        low1, high1 = 5, 15
        low2, high2 = 5, 40

        # Find intersecting values in frequency vector
        idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
        idx_2 = np.logical_and(freqs >= low2, freqs <= high2)

        # Compute the absolute power by approximating the area under the curve
        power1 = simpson(psd[idx_1], dx=freq_res)
        power2 = simpson(psd[idx_2], dx=freq_res)

        return power1 / power2

    elif freq_met_type == "iorSQI":
        # iorSQI, 5-40 in band, 0-fs/2 - 5-40 outband, new(?) metric comparing ECG complex power to everything else, closest to SNR?
        low1, high1 = 5, 40
        low2, high2 = 0, fs / 2

        # Find intersecting values in frequency vector
        idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
        idx_2 = np.logical_and(freqs >= low2, freqs <= high2)

        # Compute the absolute power by approximating the area under the curve
        power1 = simpson(psd[idx_1], dx=freq_res)
        power2 = simpson(psd[idx_2], dx=freq_res)

        return power1 / (power2 - power1)

    elif freq_met_type == "basSQI":
        # basSQI, 1-40 in band, 0-40 out band...metric of the baseline wander, how effective and/or necessary baseline removal will be
        low1, high1 = 1, 40
        low2, high2 = 0, 40

        # Find intersecting values in frequency vector
        idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
        idx_2 = np.logical_and(freqs >= low2, freqs <= high2)

        # Compute the absolute power by approximating the area under the curve
        power1 = simpson(psd[idx_1], dx=freq_res)
        power2 = simpson(psd[idx_2], dx=freq_res)

        return power1 / power2


def getKSQI(data, data_f, ecg, k_thres):
    """Calculate kSQI."""
    rw, cl = data.shape
    B = np.zeros(cl - 1)
    BB = np.zeros(cl - 1)
    Kurt = []
    # kuur = np.zeros(cl)
    for C in range(cl - 1):
        kur = kurtosis(data[:, C])  # ,bias=False
        Kurt.append(kur)
        # kuur[C] = kur
        if kur > k_thres:
            B[C] = 1
            BB[C] = 1
        if np.max(abs(data_f[:, C])) >= 4:
            BB[C] = 0
    cnt = len(np.where(B == 1)[0])
    kSQI = cnt / len(B)
    # print(kSQI)
    cnt = len(np.where(BB == 1)[0])
    M_kSQI = cnt / len(BB)
    """print(B)
    print(BB)
    K = np.zeros(len(ecg))
    for i in range(len(kuur)):
        K[i*3200:i*3200+3200] = kuur[i]
    plottitles = ["ECG", "Kurtosis"]
    fig = make_subplots(rows=2, cols=1, subplot_titles=plottitles, vertical_spacing=0.1, horizontal_spacing=0.07, shared_xaxes='all')
    fig.add_trace(go.Scatter(y=ecg, name='Raw ECG', legendgroup="Raw ECG"), row=1, col=1)
    fig.add_trace(go.Scatter(y=K, name='Kurtosis', legendgroup="Kurtosis (K)"), row=2, col=1)
    fig.update_yaxes(title_text="mV", row=1, col=1)
    fig.update_yaxes(title_text="K", row=2, col=1)
    fig.update_layout(title_text=" Noise -- Raw ECG-mean", title_x=0.5)
    plot(fig, filename="ECG vs K.html")"""
    return kSQI, M_kSQI, Kurt
