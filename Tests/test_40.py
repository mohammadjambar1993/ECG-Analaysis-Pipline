import numpy as np
import matplotlib.pyplot as plt
from plotly.offline import plot
from plotly.subplots import make_subplots
from types import SimpleNamespace
from pathlib import Path

import test_twoshortfiles as sf

if __name__ == "__main__":
    data_path = Path(
        r"G:\Shared drives\RD2 - TECHNOLOGY DEVELOPMENT - 2023\RD2.6 Motion Artefact\Data\40. XXS smaller electrodes"
    )
    save_path = data_path / "save_path"
    fig_path = data_path / "figures"

    save_path.mkdir(exist_ok=True)
    fig_path.mkdir(exist_ok=True)
    cfg = SimpleNamespace(**{"version": "devtool"})

    all_paths = sorted([x for x in data_path.glob("**/*") if x.name.endswith(".csv")])
    trials = [sf.trial_info(x) for x in all_paths]
    IDs = sorted(set([x.ID for x in trials]))
    sets = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]]
    for ID in IDs:
        if ID == "ID1":
            continue
        for ID_garment_trials in sets[:1]:
            if not ID_garment_trials[0] in [int(x.num) for x in trials if x.ID == ID]:
                continue
            fig = None
            for col, num in enumerate(ID_garment_trials):
                compare_trials = [
                    x for x in trials if (x.num == str(num)) & (x.ID == ID)
                ]
                for p, trial in enumerate(compare_trials):
                    print("")
                    print(trial.trial_name)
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
                    ) = sf.pipe(trial, save_path / trial.trial_name, cfg)

                    fig = sf.plotly_plot(
                        ts_filt,
                        ecg_filt,
                        rpeaks,
                        qual["conf_pckt"],
                        ts_interp,
                        lead_off,
                        fig=fig,
                        # save_path=save_path / trial.trial_name,
                        option=p + 1,
                        col=col + 1,
                        opt_name=trial.garment + "_",
                        ncols=2,
                        # title=trial.trial_name,
                    )

            title = f"{ID}_set {ID_garment_trials[0]} and {ID_garment_trials[1]} - {compare_trials[0].garment} vs {compare_trials[1].garment}"
            fig.update_layout(title=title)
            fig.layout.annotations[0].update(text=str(ID_garment_trials[0]))
            fig.layout.annotations[1].update(text=str(ID_garment_trials[1]))
            plot(fig, filename=str(fig_path / (title + ".html")))
            print("done")
