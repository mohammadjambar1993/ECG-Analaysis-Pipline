import os
import numpy as np
import pandas as pd

def get_extrapolated_labels(tidx, lab):
    
    labs = np.zeros(tidx[-1] - tidx[0])
    # create timestamp for each ms in this case --> change to suit signal sampling frequency
    ts = np.arange(tidx[0], tidx[-1])
    for ix in range(1, len(tidx)):
        t_strt, t_end = tidx[ix - 1], tidx[ix]
        t_idx = np.where((ts >= t_strt) & (ts < t_end))
        labs[t_idx] = lab[ix - 1]

    labs_idx = np.arange(tidx[0], tidx[-1])
    return labs, labs_idx

def get_act_val(act_):
    # convert activity labels into integer values based on the need
    act_strs = np.array(['Running', 'Walking', 'Sitting/Standing', 'Resting', 'Lying down', 'Other', 'Indeterminable'])
    act_int = []
    for a in act_:
        int_ = np.where(act_strs == a)[0][0]
        act_int.append(int_)
    return np.array(act_int)


data_folder = './Data/' # folder where backend data has been stored up
act_file = [f for f in os.listdir(data_folder + '/') if 'activity' in f][0]

# load dataframe and osrt in ascending order
df_activity = pd.read_csv(data_folder + '/' + act_file)
df_activity = df_activity.sort_values(by='timestamp')
# activity labels from the backend
acts = df_activity.value.values
# convert activity into binary
# ['Running','Walking','Resting','Lying down','Other','Indeterminable'] --> [0, 1, 2, 3, 4, 5]
acts_int = get_act_val(acts)
# idx are the unix timestamp values
unix_ts = np.array(df_activity['timestamp'].values / 1000, dtype=int)
labels_exp, labels_idx = get_extrapolated_labels(unix_ts, acts_int)

