import numpy as np
import matplotlib.pyplot as plt
from plotly.offline import plot
from plotly.subplots import make_subplots
from types import SimpleNamespace
from pathlib import Path
from dataclasses import dataclass

import test_twoshortfiles as sf


@dataclass
class trial_info:
    """Gets trial name, ID, garment and trial number from Path object.
    Edit for your specific file naming requirements."""

    def __init__(self, file_path):
        self.path = file_path
        self.trial_name = (
            file_path.name.split("-")[0]
            + "_"
            + file_path.name.split("-")[-1].replace(".csv", "")
        )
        self.ID = self.trial_name.split("_")[1]
        self.garment = self.trial_name.split("_")[1]
        self.num = self.trial_name.split("_")[-1].replace("config", "")


if __name__ == "__main__":
    root_path = Path(r"G:\My Drive\Other\other testing\For  Lais\P4")
    data_path = root_path / "raw"
    save_path = root_path / "preprocess"
    res_path = root_path / "results"

    save_path.mkdir(exist_ok=True)
    res_path.mkdir(exist_ok=True)
    cfg = SimpleNamespace(**{"version": "devtool"})

    all_paths = sorted([x for x in data_path.glob("**/*") if x.name.endswith(".csv")])
    trials = [trial_info(x) for x in all_paths]

    for trial in trials:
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
            save_path=res_path,
            opt_name="",
            title=trial.trial_name,
        )

        sf.write_perc_usable(res_path, trial, qual, ts_filt, window="10s")
