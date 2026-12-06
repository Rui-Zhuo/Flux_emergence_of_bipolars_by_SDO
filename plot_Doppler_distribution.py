import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sunpy.map
import os
import re

save_or_not = 1
Br_dir = 'E:/Research/Data/SDO/HMI/SHARP/AR3664/'
Dop_res_dir = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/clean/'
save_dir = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/hist/'

def find_matched_file(target_dir, timestamp, file_suffix):
    for fn in os.listdir(target_dir):
        file_path = os.path.join(target_dir, fn)
        if (os.path.isfile(file_path) and 
            timestamp in fn and 
            fn.endswith(file_suffix)):
            return os.path.abspath(file_path) 
    return None

pattern = r'data_analysisresidual_(\d{8}_\d{2})0000\.npy'
Br_suffix = '.Br.fits'

Dop_res_files = [f for f in os.listdir(Dop_res_dir) if f.endswith('.npy')]

for Dop_res_fn in Dop_res_files:
    Dop_res_path = os.path.join(Dop_res_dir, Dop_res_fn)
    
    if not (os.path.isfile(Dop_res_path) and Dop_res_fn.endswith('.npy')):
        continue
    
    match = re.search(pattern, Dop_res_fn)
    
    if match:
        timestamp = match.group(1) + '0000'
    else:
        continue
    
    Br_path = find_matched_file(Br_dir, timestamp, Br_suffix)
    
    if Br_path is None:
        continue
    
    Dop_res_path = os.path.join(Dop_res_dir, Dop_res_fn)
    Dop_res = np.load(Dop_res_path)
    
    plt.figure(figsize=(10, 6), facecolor='white')
    
    n, bins, patches = plt.hist(
        Dop_res.flatten(),
        bins=60,
        range=[-1500, 1500],
        density=True,
        edgecolor='white',
        linewidth=0.8,
        alpha=0.9
    )
    
    mean_vlos = np.nanmean(Dop_res.flatten())
    plt.axvline(mean_vlos, color='k', linestyle='--', linewidth=2, 
                label=f'Avg. {mean_vlos:.2f} m/s')
    
    plt.title(timestamp, fontsize=14)
    plt.xlabel(r'$V_{los}$ (m/s)', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid()
    plt.legend(fontsize=10, loc='upper right')
    plt.xlim([-1500, 1500])
    plt.tight_layout()
    
    if save_or_not == 1:
        save_fn = f'Doppler_hist_{timestamp}.png'
        save_path = os.path.join(save_dir, save_fn)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()