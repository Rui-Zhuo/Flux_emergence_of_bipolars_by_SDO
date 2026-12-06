import numpy as np
import sunpy
import sunpy.map
from scipy import signal
from numpy.linalg import solve
from glob import glob
from datetime import datetime
import os
from pathlib import Path

from scipy.linalg import lstsq

ROOT_DIR = r'E:/Research/Data/SDO/HMI/SHARP/AR3664/'
SAVE_DIR = r'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/DAVE_result/saveData/'
DATE_FOLDERS = ['20240504', '20240505', '20240506', '20240507', '20240508', '20240509']
WINDOW_SIZE = 20

os.makedirs(SAVE_DIR, exist_ok=True)

def load_all_hmi_files(root_dir, date_folders):
    all_br = []
    all_bp = []
    all_bt = []
    
    for date in date_folders:
        folder = os.path.join(root_dir, date)
        if not os.path.exists(folder):
            print(f'Skipping inexistent folder: {folder}')
            continue
        
        br_files = sorted(glob(os.path.join(folder, '*.Br.fits')))
        bp_files = sorted(glob(os.path.join(folder, '*.Bp.fits')))
        bt_files = sorted(glob(os.path.join(folder, '*.Bt.fits')))
        
        all_br.extend(br_files)
        all_bp.extend(bp_files)
        all_bt.extend(bt_files)
    
    def get_time_str(filepath):
        return Path(filepath).stem.split('.')[-2]
    
    all_br.sort(key=get_time_str)
    all_bp.sort(key=get_time_str)
    all_bt.sort(key=get_time_str)
    
    print(f'Extract files in total: Br={len(all_br)}, Bp={len(all_bp)}, Bt={len(all_bt)}')
    return all_br, all_bp, all_bt

files_br, files_bp, files_bt = load_all_hmi_files(ROOT_DIR, DATE_FOLDERS)
total_pairs = len(files_br) - 1
print(f'Will conduct {total_pairs} DAVE4VM calculations')

def odiff(image):
    c1 = 0.12019
    c2 = 0.74038
    
    a1 = np.roll(image, -2, axis=1)
    a2 = np.roll(image, -1, axis=1)
    a3 = np.roll(image, 1, axis=1)
    a4 = np.roll(image, 2, axis=1)
    
    b1 = np.roll(image, -2, axis=0)
    b2 = np.roll(image, -1, axis=0)
    b3 = np.roll(image, 1, axis=0)
    b4 = np.roll(image, 2, axis=0)
    
    dx = (-c1*a1 + c2*a2 - c2*a3 + c1*a4)
    dy = (-c1*b1 + c2*b2 - c2*b3 + c1*b4)
    return dx, dy

def the_matrix(bx, bxx, bxy, by, byx, byy, bz, bzx, bzy,
               bzt, psf, psfx, psfy, psfxx, psfyy, psfxy):
    G = signal.convolve(bz*bz, psf, mode='same', method='fft')        
    GGx = bz * bzx
    Gx = signal.convolve(GGx, psf, mode='same', method='fft')
    xGx = signal.convolve(GGx, psfx, mode='same', method='fft')
    yGx = signal.convolve(GGx, psfy, mode='same', method='fft')
    GGy = bz * bzy
    Gy = signal.convolve(GGy, psf, mode='same', method='fft')
    xGy = signal.convolve(GGy, psfx, mode='same', method='fft')
    yGy = signal.convolve(GGy, psfy, mode='same', method='fft')
    Ht = signal.convolve(bzt*bz, psf, mode='same', method='fft')
    GGxx = bzx * bzx
    Gxx = signal.convolve(GGxx, psf, mode='same', method='fft')
    GGyy = bzy * bzy
    Gyy = signal.convolve(GGyy, psf, mode='same', method='fft')
    GGxy = bzx * bzy
    Gxy = signal.convolve(GGxy, psf, mode='same', method='fft')
    GGtx = bzt * bzx
    Gtx = signal.convolve(GGtx, psf, mode='same', method='fft')
    GGty = bzt * bzy
    Gty = signal.convolve(GGty, psf, mode='same', method='fft')
    xGxx = signal.convolve(GGxx, psfx, mode='same', method='fft')
    xGyy = signal.convolve(GGyy, psfx, mode='same', method='fft')
    xGxy = signal.convolve(GGxy, psfx, mode='same', method='fft')
    xGtx = signal.convolve(GGtx, psfx, mode='same', method='fft')
    xGty = signal.convolve(GGty, psfx, mode='same', method='fft')
    yGxx = signal.convolve(GGxx, psfy, mode='same', method='fft')
    yGyy = signal.convolve(GGyy, psfy, mode='same', method='fft')
    yGxy = signal.convolve(GGxy, psfy, mode='same', method='fft')
    yGtx = signal.convolve(GGtx, psfy, mode='same', method='fft')
    yGty = signal.convolve(GGty, psfy, mode='same', method='fft')
    xxGxx = signal.convolve(GGxx, psfxx, mode='same', method='fft')
    xxGxy = signal.convolve(GGxy, psfxx, mode='same', method='fft')
    xxGyy = signal.convolve(GGyy, psfxx, mode='same', method='fft')
    xyGxx = signal.convolve(GGxx, psfxy, mode='same', method='fft')
    xyGxy = signal.convolve(GGxy, psfxy, mode='same', method='fft')
    xyGyy = signal.convolve(GGyy, psfxy, mode='same', method='fft')
    yyGxx = signal.convolve(GGxx, psfyy, mode='same', method='fft')
    yyGxy = signal.convolve(GGxy, psfyy, mode='same', method='fft')
    yyGyy = signal.convolve(GGyy, psfyy, mode='same', method='fft')
    Gtt = signal.convolve(bzt*bzt, psf, mode='same', method='fft')

    BxBx = signal.convolve(bx*bx, psf, mode='same', method='fft')
    ByBy = signal.convolve(by*by, psf, mode='same', method='fft')
    BxBy = signal.convolve(bx*by, psf, mode='same', method='fft')
    BzBx = signal.convolve(bz*bx, psf, mode='same', method='fft')
    BzBy = signal.convolve(bz*by, psf, mode='same', method='fft')
    mbxbxx = bx * bxx
    BxBxx = signal.convolve(mbxbxx, psf, mode='same', method='fft')
    mbxbyy = bx * byy
    BxByy = signal.convolve(mbxbyy, psf, mode='same', method='fft')
    mbxxbxx = bxx * bxx
    BxxBxx = signal.convolve(mbxxbxx, psf, mode='same', method='fft')
    mbyybyy = byy * byy
    ByyByy = signal.convolve(mbyybyy, psf, mode='same', method='fft')
    mbxxbyy = bxx * byy
    BxxByy = signal.convolve(mbxxbyy, psf, mode='same', method='fft')
    mbybxx = by * bxx
    ByBxx = signal.convolve(mbybxx, psf, mode='same', method='fft')
    mbybyy = by * byy
    ByByy = signal.convolve(mbybyy, psf, mode='same', method='fft')
    mbzbxx = bz * bxx
    BzBxx = signal.convolve(mbzbxx, psf, mode='same', method='fft')
    mbzbyy = bz * byy
    BzByy = signal.convolve(mbzbyy, psf, mode='same', method='fft')
    mbztbxx = bzt * bxx
    BztBxx = signal.convolve(mbztbxx, psf, mode='same', method='fft')
    mbztbyy = bzt * byy
    BztByy = signal.convolve(mbztbyy, psf, mode='same', method='fft')
    mbzxbx = bzx * bx
    BzxBx = signal.convolve(mbzxbx, psf, mode='same', method='fft')
    mbzxby = bzx * by
    BzxBy = signal.convolve(mbzxby, psf, mode='same', method='fft')
    mbzxbxx = bzx * bxx
    BzxBxx = signal.convolve(mbzxbxx, psf, mode='same', method='fft')
    mbzxbyy = bzx * byy
    BzxByy = signal.convolve(mbzxbyy, psf, mode='same', method='fft')
    mbzybx = bzy * bx
    BzyBx = signal.convolve(mbzybx, psf, mode='same', method='fft')
    mbzyby = bzy * by
    BzyBy = signal.convolve(mbzyby, psf, mode='same', method='fft')
    mbzybxx = bzy * bxx
    BzyBxx = signal.convolve(mbzybxx, psf, mode='same', method='fft')
    mbzybyy = bzy * byy
    BzyByy = signal.convolve(mbzybyy, psf, mode='same', method='fft')
    BztBx = signal.convolve(bzt*bx, psf, mode='same', method='fft')
    BztBy = signal.convolve(bzt*by, psf, mode='same', method='fft')
    xBzxBx = signal.convolve(mbzxbx, psfx, mode='same', method='fft')
    xBzxBy = signal.convolve(mbzxby, psfx, mode='same', method='fft')
    xBzyBx = signal.convolve(mbzybx, psfx, mode='same', method='fft')
    xBzyBy = signal.convolve(mbzyby, psfx, mode='same', method='fft')
    yBzyBx = signal.convolve(mbzybx, psfy, mode='same', method='fft')
    yBzyBy = signal.convolve(mbzyby, psfy, mode='same', method='fft')
    yBzxBx = signal.convolve(mbzxbx, psfy, mode='same', method='fft')
    yBzxBy = signal.convolve(mbzxby, psfy, mode='same', method='fft')
    yBxBxx = signal.convolve(mbxbxx, psfy, mode='same', method='fft')
    yBxByy = signal.convolve(mbxbyy, psfy, mode='same', method='fft')
    yByBxx = signal.convolve(mbybxx, psfy, mode='same', method='fft')
    yByByy = signal.convolve(mbybyy, psfy, mode='same', method='fft')
    xByBxx = signal.convolve(mbybxx, psfx, mode='same', method='fft')
    xByByy = signal.convolve(mbybyy, psfx, mode='same', method='fft')
    xBzxBxx = signal.convolve(mbzxbxx, psfx, mode='same', method='fft')
    xBzxByy = signal.convolve(mbzxbyy, psfx, mode='same', method='fft')
    yBzxBxx = signal.convolve(mbzxbxx, psfy, mode='same', method='fft')
    yBzxByy = signal.convolve(mbzxbyy, psfy, mode='same', method='fft')
    xBxxBxx = signal.convolve(mbxxbxx, psfx, mode='same', method='fft')
    xBxxByy = signal.convolve(mbxxbyy, psfx, mode='same', method='fft')
    xByyByy = signal.convolve(mbyybyy, psfx, mode='same', method='fft')
    yBxxBxx = signal.convolve(mbxxbxx, psfy, mode='same', method='fft')
    yBxxByy = signal.convolve(mbxxbyy, psfy, mode='same', method='fft')
    yByyByy = signal.convolve(mbyybyy, psfy, mode='same', method='fft')
    xBxBxx = signal.convolve(mbxbxx, psfx, mode='same', method='fft')
    xBxByy = signal.convolve(mbxbyy, psfx, mode='same', method='fft')
    xBzBxx = signal.convolve(mbzbxx, psfx, mode='same', method='fft')
    xBzByy = signal.convolve(mbzbyy, psfx, mode='same', method='fft')
    xBztBxx = signal.convolve(mbztbxx, psfx, mode='same', method='fft')
    xBztByy = signal.convolve(mbztbyy, psfx, mode='same', method='fft')
    yBztBxx = signal.convolve(mbztbxx, psfy, mode='same', method='fft')
    yBztByy = signal.convolve(mbztbyy, psfy, mode='same', method='fft')
    xyBxxBxx = signal.convolve(mbxxbxx, psfxy, mode='same', method='fft')
    xyBxxByy = signal.convolve(mbxxbyy, psfxy, mode='same', method='fft')
    xyByyByy = signal.convolve(mbyybyy, psfxy, mode='same', method='fft')
    xyBzxBxx = signal.convolve(mbzxbxx, psfxy, mode='same', method='fft')
    xyBzxByy = signal.convolve(mbzxbyy, psfxy, mode='same', method='fft')
    xyBzyBxx = signal.convolve(mbzybxx, psfxy, mode='same', method='fft')
    xyBzyByy = signal.convolve(mbzybyy, psfxy, mode='same', method='fft')
    yBzBxx = signal.convolve(mbzbxx, psfy, mode='same', method='fft')
    yBzByy = signal.convolve(mbzbyy, psfy, mode='same', method='fft')
    xBzyBxx = signal.convolve(mbzybxx, psfx, mode='same', method='fft')
    xBzyByy = signal.convolve(mbzybyy, psfx, mode='same', method='fft')
    yBzyBxx = signal.convolve(mbzybxx, psfy, mode='same', method='fft')
    yBzyByy = signal.convolve(mbzybyy, psfy, mode='same', method='fft')
    xxBxxBxx = signal.convolve(mbxxbxx, psfxx, mode='same', method='fft')
    xxBxxByy = signal.convolve(mbxxbyy, psfxx, mode='same', method='fft')
    xxByyByy = signal.convolve(mbyybyy, psfxx, mode='same', method='fft')
    xxBzxBxx = signal.convolve(mbzxbxx, psfxx, mode='same', method='fft')
    xxBzyBxx = signal.convolve(mbzybxx, psfxx, mode='same', method='fft')
    xxBzxByy = signal.convolve(mbzxbyy, psfxx, mode='same', method='fft')
    xxBzyByy = signal.convolve(mbzybyy, psfxx, mode='same', method='fft')
    yyBxxBxx = signal.convolve(mbxxbxx, psfyy, mode='same', method='fft')
    yyBxxByy = signal.convolve(mbxxbyy, psfyy, mode='same', method='fft')
    yyByyByy = signal.convolve(mbyybyy, psfyy, mode='same', method='fft')
    yyBzyBxx = signal.convolve(mbzybxx, psfyy, mode='same', method='fft')
    yyBzyByy = signal.convolve(mbzybyy, psfyy, mode='same', method='fft')
    yyBzxBxx = signal.convolve(mbzxbxx, psfyy, mode='same', method='fft')
    yyBzxByy = signal.convolve(mbzxbyy, psfyy, mode='same', method='fft')

    A = np.stack((Gxx, Gxy, Gx + xGxx, Gx + yGxy, yGxx, xGxy, -BzxBxx - BzxByy,
                  -BzxBx - xBzxBxx - xBzxByy, -BzxBy - yBzxBxx - yBzxByy, Gtx,
                  Gxy, Gyy, Gy + xGxy, Gy + yGyy, yGxy, xGyy, -BzyBxx - BzyByy,
                  -BzyBx - xBzyBxx - xBzyByy, -BzyBy - yBzyBxx - yBzyByy, Gty,
                  Gx + xGxx, Gy + xGxy, G + 2 * xGx + xxGxx, G + xGx + xyGxy + yGy,
                  xyGxx + yGx, xGy + xxGxy, -BzBxx - BzByy - xBzxBxx - xBzxByy,
                  -BzBx - xBzBxx - xBzByy - xBzxBx - xxBzxBxx - xxBzxByy,
                  -BzBy - xBzxBy - xyBzxBxx - xyBzxByy - yBzBxx - yBzByy, Ht + xGtx,
                  Gx + yGxy, Gy + yGyy, G + xGx + xyGxy + yGy, G + 2 * yGy + yyGyy,
                  yGx + yyGxy, xGy + xyGyy, -BzBxx - BzByy - yBzyBxx - yBzyByy,
                  -BzBx - xBzBxx - xBzByy - xyBzyBxx - xyBzyByy - yBzyBx,
                  -BzBy - yBzBxx - yBzByy - yBzyBy - yyBzyBxx - yyBzyByy, Ht + yGty,
                  yGxx, yGxy, xyGxx + yGx, yGx + yyGxy, yyGxx, xyGxy, -yBzxBxx - yBzxByy,
                  -xyBzxBxx - xyBzxByy - yBzxBx, -yBzxBy - yyBzxBxx - yyBzxByy, yGtx,
                  xGxy, xGyy, xGy + xxGxy, xGy + xyGyy, xyGxy, xxGyy, -xBzyBxx - xBzyByy,
                  -xBzyBx - xxBzyBxx - xxBzyByy, -xBzyBy - xyBzyBxx - xyBzyByy, xGty,
                  -BzxBxx - BzxByy, -BzyBxx - BzyByy, -BzBxx - BzByy - xBzxBxx - xBzxByy,
                  -BzBxx - BzByy - yBzyBxx - yBzyByy, -yBzxBxx - yBzxByy, -xBzyBxx - xBzyByy,
                  BxxBxx + 2 * BxxByy + ByyByy, BxBxx + BxByy + xBxxBxx + 2 * xBxxByy + xByyByy,
                  ByBxx + ByByy + yBxxBxx + 2 * yBxxByy + yByyByy, -BztBxx - BztByy,
                  -BzxBx - xBzxBxx - xBzxByy, -BzyBx - xBzyBxx - xBzyByy,
                  -BzBx - xBzBxx - xBzByy - xBzxBx - xxBzxBxx - xxBzxByy,
                  -BzBx - xBzBxx - xBzByy - xyBzyBxx - xyBzyByy - yBzyBx,
                  -xyBzxBxx - xyBzxByy - yBzxBx, -xBzyBx - xxBzyBxx - xxBzyByy,
                  BxBxx + BxByy + xBxxBxx + 2 * xBxxByy + xByyByy,
                  BxBx + 2 * xBxBxx + 2 * xBxByy + xxBxxBxx + 2 * xxBxxByy + xxByyByy,
                  BxBy + xByBxx + xByByy + xyBxxBxx + 2 * xyBxxByy + xyByyByy + yBxBxx + yBxByy,
                  -BztBx - xBztBxx - xBztByy, -BzxBy - yBzxBxx - yBzxByy,
                  -BzyBy - yBzyBxx - yBzyByy, -BzBy - xBzxBy - xyBzxBxx - xyBzxByy - yBzBxx - yBzByy,
                  -BzBy - yBzBxx - yBzByy - yBzyBy - yyBzyBxx - yyBzyByy,
                  -yBzxBy - yyBzxBxx - yyBzxByy, -xBzyBy - xyBzyBxx - xyBzyByy,
                  ByBxx + ByByy + yBxxBxx + 2 * yBxxByy + yByyByy,
                  BxBy + xByBxx + xByByy + xyBxxBxx + 2 * xyBxxByy + xyByyByy + yBxBxx + yBxByy,
                  ByBy + 2 * yByBxx + 2 * yByByy + yyBxxBxx + 2 * yyBxxByy + yyByyByy,
                  -BztBy - yBztBxx - yBztByy, Gtx, Gty, Ht + xGtx, Ht + yGty, yGtx, xGty,
                  -BztBxx - BztByy, -BztBx - xBztBxx - xBztByy, -BztBy - yBztBxx - yBztByy,
                  Gtt), axis=0)
    return A

for idx in range(total_pairs):
    print(f'Begin processing the {idx+1}/{total_pairs} pair...')
    
    br1, bp1, bt1 = files_br[idx], files_bp[idx], files_bt[idx]
    br2, bp2, bt2 = files_br[idx+1], files_bp[idx+1], files_bt[idx+1]
    
    time_str = Path(br1).stem.split('.')[-2]
    save_path = os.path.join(SAVE_DIR, f'dave_uvw_{time_str}.npz')
    
    if os.path.exists(save_path):
        print(f'Skipping calculated pair: {save_path}')
        continue
    
    try:
        map_br1 = sunpy.map.Map(br1)
        map_bp1 = sunpy.map.Map(bp1)
        map_bt1 = sunpy.map.Map(bt1)
        map_br2 = sunpy.map.Map(br2)
        map_bp2 = sunpy.map.Map(bp2)
        map_bt2 = sunpy.map.Map(bt2)
        
        bx1 = map_bp1.data
        by1 = -map_bt1.data
        bz1 = map_br1.data
        bx2 = map_bp2.data
        by2 = -map_bt2.data
        bz2 = map_br2.data
        meta = map_br1.meta
        
        t1 = datetime.strptime(meta['date-obs'], '%Y-%m-%dT%H:%M:%S.%f')
        t2 = datetime.strptime(map_br2.meta['date-obs'], '%Y-%m-%dT%H:%M:%S.%f')
        dt = (t2 - t1).total_seconds()
        
        dx = (2 * np.pi * 6.955e8 * meta['CDELT2'] / 360) / 1000
        dy = dx
        
        bzt = (bz2 - bz1) / dt
        bx = (bx1 + bx2) / 2
        by = (by1 + by2) / 2
        bz = (bz1 + bz2) / 2
        
        bxx, bxy = odiff(bx)
        byx, byy = odiff(by)
        bzx, bzy = odiff(bz)
        
        bxx /= dx
        bxy /= dy
        byx /= dx
        byy /= dy
        bzx /= dx
        bzy /= dy
        
        nw = 2 * (WINDOW_SIZE // 2) + 1
        nw2 = np.arange(nw) - (nw // 2)
        x = np.tile(nw2, (nw, 1)) * dx
        y = np.tile(nw2.reshape(-1, 1), (1, nw)) * dy
        
        psf = np.ones((nw, nw), dtype=np.float64)
        psf /= np.sum(psf)
        psfx = psf * x
        psfy = psf * y
        psfxx = psf * x**2
        psfyy = psf * y**2
        psfxy = psf * x * y
        
        sz = bz.shape
        AM = the_matrix(bx, bxx, bxy, by, byx, byy, bz, bzx, bzy, bzt,
                        psf, psfx, psfy, psfxx, psfyy, psfxy)
        AM = AM.reshape(10, 10, sz[0], sz[1])
        trc = np.trace(AM, axis1=0, axis2=1)
        index = np.where(trc > 1)
        
        U0 = np.zeros(sz)
        V0 = np.zeros(sz)
        UX = np.zeros(sz)
        VY = np.zeros(sz)
        UY = np.zeros(sz)
        VX = np.zeros(sz)
        W0 = np.zeros(sz)
        WX = np.zeros(sz)
        WY = np.zeros(sz)
        
        for i, j in zip(index[0], index[1]):
            AA = AM[:, :, i, j]
            GA = AA[:9, :9]
            FA = -AA[9, :9]
            vec = solve(GA, FA)
            U0[i,j], V0[i,j], UX[i,j], VY[i,j], UY[i,j], VX[i,j], W0[i,j], WX[i,j], WY[i,j] = vec
        
        x_inds, y_inds = np.arange(sz[1]), np.arange(sz[0])
        cx, cy = (sz[1]-1)/2, (sz[0]-1)/2
        X, Y = np.meshgrid(x_inds - cx, y_inds - cy)
        
        U = U0 + UX * X + UY * Y
        V = V0 + VX * X + VY * Y
        W = W0 + WX * X + WY * Y
        
        np.savez_compressed(save_path,
            U = U.astype(np.float32),
            V = V.astype(np.float32),
            W = W.astype(np.float32)
        )
        
        print(f'Saved NPZ file to: {save_path}')
        
        del map_br1, map_bp1, map_bt1, map_br2, map_bp2, map_bt2
        del U0, V0, UX, VY, UY, VX, W0, WX, WY, AM
        
    except Exception as e:
        print(f'===!!! WARNING: calculation failed: {str(e)}')
        continue

print('All calculations are DONE!')