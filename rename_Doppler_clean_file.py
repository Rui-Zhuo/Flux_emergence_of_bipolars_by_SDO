import os
import re

def extract_timestamp(fits_fn):
    pattern = r'(\d{8})_(\d{6})'
    match = re.search(pattern, fits_fn)
    return f'{match.group(1)}_{match.group(2)}'

folder_raw = r'E:/Research/Data/SDO/HMI/SHARP/Dopplergram/'
folder_res = r'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/clean/'

files_raw = [f for f in os.listdir(folder_raw) 
           if os.path.isfile(os.path.join(folder_raw, f))
           and f.endswith('.fits')]
files_res = [f for f in os.listdir(folder_res) 
           if os.path.isfile(os.path.join(folder_res, f))
           and f.endswith('.npy')]

for idx, (file_raw, file_res) in enumerate(zip(files_raw, files_res)):
    timestamp = extract_timestamp(file_raw)
    file_res_new = f'data_analysisresidual_{timestamp}.npy'
    old_npy_path = os.path.join(folder_res, file_res)
    new_npy_path = os.path.join(folder_res, file_res_new)
        
    os.rename(old_npy_path, new_npy_path)
    print(f'Rename file: {file_res:>30s} to {file_res_new}')

print('Done!')