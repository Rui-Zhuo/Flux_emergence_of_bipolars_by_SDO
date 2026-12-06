import numpy as np
import matplotlib.pyplot as plt
import sunpy.map
import pyvista as pv

def save_hmi_texture(
    fits_path,
    out_png="hmi_texture.png",
    vmin=-300,
    vmax=300,
):
    m = sunpy.map.Map(fits_path)
    data = np.nan_to_num(m.data)
    
    nlat, nlon = data.shape
    
    lon = np.linspace(0, 360, nlon)
    sinlat = np.linspace(-1, 1, nlat)
    lat = 90 * np.arcsin(sinlat)
    
    plt.pcolormesh(lon, lat, data, cmap="bwr", vmin=vmin, vmax=vmax)
    plt.axis("equal")
    plt.axis("off")
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)

    plt.savefig(out_png, dpi=300, pad_inches=0)
    
    plt.close()
    return out_png

def make_textured_sphere(radius=1):
    sphere = pv.Sphere(
        radius=radius,
        theta_resolution=300,
        phi_resolution=300,
    )
    pts = sphere.points
    x = pts[:,0]
    y = pts[:,1]
    z = pts[:,2]
    r = np.sqrt(x*x+y*y+z*z)
    lon = np.arctan2(y,x)
    lat = np.arcsin(z/r)
    # UV纹理坐标
    u = (lon + np.pi)/(2*np.pi)
    v = (lat + np.pi/2)/np.pi
    uv = np.column_stack((u,v))
    sphere.active_texture_coordinates = uv
    return sphere

def show_hmi_texture(img_path):
    radius = 2
    sphere = make_textured_sphere(radius=radius)
    texture = pv.read_texture(img_path)

    pl = pv.Plotter()
    # 绘制带磁图纹理球面
    pl.add_mesh(
        sphere,
        texture=texture,
        smooth_shading=True,
    )

    # ========== 1. 太阳自转轴 + 极点文字 ==========
    axis_extend = radius * 1.3
    sun_axis = pv.Line([0, 0, -axis_extend], [0, 0, axis_extend])
    pl.add_mesh(sun_axis, color="black", line_width=3)
    # pl.add_text("North Pole", (0, 0, axis_extend + 0.1), font_size=14, color="crimson")
    # pl.add_text("South Pole", (0, 0, -axis_extend - 0.1), font_size=14, color="crimson")

    # ========== 2. 新增：经纬度网格 ==========
    grid_color = (0.1, 0.1, 0.1)
    line_width = 2
    opacity = 1

    # 纬线（等纬度圈）
    n_lat = 10
    phi_list = np.linspace(0, np.pi, n_lat+1)
    for phi in phi_list:
        theta_arr = np.linspace(0, 2*np.pi, 200)
        xc = radius * np.sin(phi) * np.cos(theta_arr)
        yc = radius * np.sin(phi) * np.sin(theta_arr)
        zc = np.full_like(xc, radius * np.cos(phi))
        ring_pts = np.column_stack([xc, yc, zc])
        ring = pv.lines_from_points(ring_pts, close=True)
        pl.add_mesh(ring, color=grid_color, line_width=line_width, opacity=opacity)

    # 经线（从北极到南极）
    n_lon = 24
    theta_list = np.linspace(0, 2*np.pi, n_lon, endpoint=False)
    for theta in theta_list:
        phi_arr = np.linspace(0, np.pi, 200)
        xc = radius * np.sin(phi_arr) * np.cos(theta)
        yc = radius * np.sin(phi_arr) * np.sin(theta)
        zc = radius * np.cos(phi_arr)
        mer_pts = np.column_stack([xc, yc, zc])
        meridian = pv.lines_from_points(mer_pts)
        pl.add_mesh(meridian, color=grid_color, line_width=line_width, opacity=opacity)

    pl.add_axes()
    # pl.add_title("HMI Synoptic Magnetogram Sphere | Solar Axis + Lon/Lat Grid", font_size=13)
    pl.enable_trackball_style()
    pl.show()

# 主运行
fits_file = r"E:/Research/Data/SDO/HMI/Synoptic/hmi.Synoptic_Mr.2284.fits"
png_file = r'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/reconstruction/hmi_texture.png'
png_file = save_hmi_texture(
    fits_file,
    png_file,
    vmin=-500,
    vmax=500,
)
show_hmi_texture(png_file)