import numpy as np
import matplotlib.pyplot as plt
import sunpy.map
import os
import re

save_or_not = 1
Br_dir = 'E:/Research/Data/SDO/HMI/SHARP/AR3664/'
Dop_raw_dir = 'E:/Research/Data/SDO/HMI/SHARP/Dopplergram/'
Dop_res_dir = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/clean/'
save_dir = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/distrib/'

def extract_timestamp(Dop_res_fn):
    pattern = r'data_analysisresidual_(\d{8}_\d{6})\.npy'
    match = re.search(pattern, Dop_res_fn)
    return match.group(1)

def find_matched_file(target_dir, timestamp, file_suffix):
    for fn in os.listdir(target_dir):
        file_path = os.path.join(target_dir, fn)
        if (os.path.isfile(file_path) and 
            timestamp in fn and 
            fn.endswith(file_suffix)):
            return os.path.abspath(file_path) 
    return None

Br_suffix = '.Br.fits'
Dop_raw_suffix = '.Dopplergram.fits'

match_results = {}
for Dop_res_fn in os.listdir(Dop_res_dir):
    Dop_res_path = os.path.join(Dop_res_dir, Dop_res_fn)
    
    if not (os.path.isfile(Dop_res_path) and Dop_res_fn.endswith('.npy')):
        continue
    
    timestamp = extract_timestamp(Dop_res_fn)
    
    Br_path = find_matched_file(Br_dir, timestamp, Br_suffix)
    Dop_raw_path = find_matched_file(Dop_raw_dir, timestamp, Dop_raw_suffix)

    if Br_path is None or Dop_raw_path is None:
        continue

    Br_map = sunpy.map.Map(Br_path)
    Br = Br_map.data
    Dop_raw_map = sunpy.map.Map(Dop_raw_path)
    Dop_raw = Dop_raw_map.data
    Dop_res = np.load(Dop_res_path)

    fig, ax2 = plt.subplots(1, 1, figsize=(10, 4)) 
    # fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8)) 

    # im1 = ax1.pcolormesh(Dop_raw, cmap='PiYG', vmin=-3000, vmax=3000)
    # cbar1 = fig.colorbar(im1, ax=ax1, label='Doppler (m/s)')

    # levels = [-1000, -500, 500, 1000]
    # im2 = ax1.contour(Br, levels=levels, cmap='bwr')
    # cbar2 = fig.colorbar(im2, ax=ax1, label='Bz (G)', extend='both')
    # ax1.axis('equal')
    # ax1.set_title('Raw')

    im3 = ax2.pcolormesh(Dop_res, cmap='PiYG', vmin=-1500, vmax=1500)
    cbar3 = fig.colorbar(im3, ax=ax2, label='Doppler (m/s)')

    levels = [-1000, -500, 500, 1000]
    im4 = ax2.contour(Br, levels=levels, cmap='bwr')
    cbar4 = fig.colorbar(im4, ax=ax2, label='Bz (G)', extend='both')
    ax2.axis('equal')
    ax2.set_title('Residual')

    plt.suptitle('Dopplergram at ' + timestamp, fontsize=14)
    plt.tight_layout()

    if save_or_not == 1:
        save_fn = 'Dopplergram_clean_' + timestamp + '.png'
        plt.savefig(save_dir + save_fn)
        plt.close()
    else:
        plt.show()