"""Render a geometric emergence schematic inspired by Zhuo et al. (2026).

Br is the normal component of a Gaussian-smoothed closed filament integral.
The curve is a conceptual geometry, not a fit to the observed magnetograms.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import CubicSpline
from PIL import Image

# Editable rendering and geometry settings; run this file without arguments.
OUTPUT_DIR = Path(__file__).resolve().parent / 'figures'
OVERWRITE_OUTPUT = True
FRAME_COUNT = 64
FRAME_DURATION_MS = 100
WIDTH, HEIGHT = 1200, 720
RADIUS = 22.0
TUBE_WIDTH = 0.24
LIFT_RANGE = (-3.2, 2.4)
LOW_ARCH_AMPLITUDES = (3.7, 3.85, 3.8)
UPPER_ARCH_AMPLITUDE = 6.0
TITLE = ('Multiple Bipolar Pairs: Photospheric Signatures of a Single\n'
         'Emerging Multi-Arched Magnetic System')
PREVIEW_ONLY = False
CMAP = LinearSegmentedColormap.from_list('radial', ['#2365c6', '#fff6e6', '#ce343b'])


def surface(x, y):
    return np.sqrt(RADIUS**2-x*x-y*y)-RADIUS


def geometry(lift, upper=False):
    # Two low arches feed two closely aligned right-hand bundle branches.
    # A branch represents a family of field lines, not a split field line.
    t = np.linspace(0, 1, 520)
    knots = np.linspace(0, 1, 7)
    x = CubicSpline(knots, [-4.5,-3.6,-2.5,-1.2,0.2,2.5,4.5])(t)
    y = CubicSpline(knots, [-0.6,0.9,0.2,-1.1,-0.5,1.0,0.1])(t)
    arch = np.minimum((t*3).astype(int), 2)
    local = t*3-arch
    amplitude = np.asarray(LOW_ARCH_AMPLITUDES)[arch]
    if upper:
        amplitude = np.where(arch==2, UPPER_ARCH_AMPLITUDE, amplitude)
        y = y + np.where(arch==2, .28*np.sin(np.pi*local)**2, 0)
    h = -3.5 + amplitude*np.sin(np.pi*local)**2 + lift
    return np.column_stack((x, y, surface(x,y)+h))


def system_radial_field(lift, x, y):
    # Equal branch fluxes sum into the common trunk. Both closed paths use
    # the same deep return; their weighted sum remains solenoidal.
    return .5*(radial_field(geometry(lift), x, y) +
               radial_field(geometry(lift, upper=True), x, y))


def radial_field(curve, x, y):
    # Close the filament well below the visible slice. Integrating dc around
    # a closed curve gives a divergence-free Gaussian-smoothed vector field.
    last, first = curve[-1], curve[0]
    deep = -10.0
    a = np.linspace(last, [last[0],last[1],deep], 50)
    b = np.linspace(a[-1], [first[0],first[1],deep], 100)
    c = np.linspace(b[-1], first, 50)
    closed = np.vstack((curve,a[1:],b[1:],c[1:]))
    dc = np.diff(closed,axis=0)
    mid = (closed[1:]+closed[:-1])/2
    z = surface(x,y)
    normals = np.stack((x/RADIUS,y/RADIUS,(z+RADIUS)/RADIUS),axis=-1)
    br = np.zeros_like(x)
    for point, tangent in zip(mid,dc):
        distance2 = (x-point[0])**2+(y-point[1])**2+(z-point[2])**2
        br += np.exp(-distance2/(2*TUBE_WIDTH**2))*np.sum(normals*tangent,axis=-1)
    return br


def frame(lift, progress, scale):
    fig = plt.figure(figsize=(WIDTH/100,HEIGHT/100),dpi=100,facecolor='#f8f7f3')
    fig.text(.045,.965,TITLE,fontsize=20,weight='bold',color='#173b48',va='top',linespacing=1.25)
    fig.text(.045,.855,'Subsurface connectivity in AR 13664  /  a conceptual emergence sequence',fontsize=12,color='#60777b')
    ax = fig.add_axes([-.075,.10,.82,.83],projection='3d',computed_zorder=False)
    ax.set_facecolor('#f8f7f3')
    xx,yy = np.meshgrid(np.linspace(-5.7,5.7,82),np.linspace(-3.3,3.3,51))
    zz = surface(xx,yy)
    curve = geometry(lift)
    br = system_radial_field(lift,xx,yy)/scale
    # Curved cutaway of the upper convection zone.
    for fixed,axis in [(-3.3,'y'),(5.7,'x')]:
        q=np.linspace(-5.7,5.7,60) if axis=='y' else np.linspace(-3.3,3.3,40)
        d=np.linspace(-5.0,0,18)
        qg,dg=np.meshgrid(q,d)
        sx=qg if axis=='y' else np.full_like(qg,fixed)
        sy=np.full_like(qg,fixed) if axis=='y' else qg
        sz=surface(sx,sy)+dg
        shade=plt.get_cmap('YlOrBr')(0.13+0.12*(-dg/5))
        shade[...,3]=.22
        ax.plot_surface(sx,sy,sz,facecolors=shade,shade=False,linewidth=0,zorder=1)
    for depth in [-5,-3.4,-1.7,0]:
        x=np.linspace(-5.7,5.7,100); y=np.full_like(x,-3.3)
        ax.plot(x,y,surface(x,y)+depth,color='#cbb99b',lw=.7,alpha=.6,zorder=2)
    # Show the shared trunk once and resolve the two right-hand branches.
    for curve, strand_count in [(geometry(lift), 9),
                                 (geometry(lift, upper=True)[346:], 7)]:
        tangent=np.gradient(curve,axis=0); tangent/=np.linalg.norm(tangent,axis=1)[:,None]
        normal=np.cross(tangent,np.array([0,0,1])); normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-10)
        binormal=np.cross(tangent,normal)
        for phase in np.linspace(0,2*np.pi,strand_count,endpoint=False):
            strand=curve+.16*(np.cos(phase)*normal+np.sin(phase)*binormal)
            above=strand[:,2]>=surface(strand[:,0],strand[:,1])
            for mask,color,zorder,lw in [(~above,'#bb822b',3,1.7),(above,'#087e91',7,2.0)]:
                xyz=strand.copy(); xyz[~mask]=np.nan
                ax.plot(*xyz.T,color=color,lw=lw,alpha=.95,zorder=zorder)
    colors=CMAP(Normalize(-1,1)(br))
    colors[...,3]=.22+.76*np.clip(np.abs(br)*2,0,1)
    ax.plot_surface(xx,yy,zz,facecolors=colors,rstride=1,cstride=1,shade=False,linewidth=0,antialiased=False,zorder=5)
    for y in [-3.3,3.3]:
        x=np.linspace(-5.7,5.7,100); ax.plot(x,x*0+y,surface(x,x*0+y),color='#b8a486',lw=1,zorder=6)
    for x in [-5.7,5.7]:
        y=np.linspace(-3.3,3.3,100); ax.plot(y*0+x,y,surface(y*0+x,y),color='#b8a486',lw=1,zorder=6)
    ax.text(-5.5,-3.5,-.7,'PHOTOSPHERE',fontsize=9,color='#705c42',zorder=10)
    ax.text(-5.5,-3.5,-4.7,'UPPER CONVECTION ZONE',fontsize=9,color='#94743e',zorder=10)
    ax.quiver(-5.3,2.8,-3.6,0,0,1.7,color='#a97728',arrow_length_ratio=.18,lw=1.8,zorder=8)
    ax.text(-5.3,2.8,-1.7,'rise',fontsize=10,color='#a97728',zorder=10)
    ax.set(xlim=(-6,6),ylim=(-3.8,3.8),zlim=(-6,5))
    ax.set_box_aspect((12,7.6,9)); ax.view_init(elev=23,azim=-66); ax.set_axis_off()
    top=fig.add_axes([.735,.36,.23,.33],facecolor='#fff6e6')
    top.imshow(br,origin='lower',extent=(-5.7,5.7,-3.3,3.3),cmap=CMAP,vmin=-1,vmax=1,interpolation='bilinear')
    top.set(xticks=[],yticks=[]); top.set_title('PHOTOSPHERIC $B_r$',fontsize=12,color='#173b48',pad=13)
    for spine in top.spines.values(): spine.set_color('#d6c8b4')
    cbax=fig.add_axes([.755,.335,.19,.012])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1,1),cmap=CMAP),cax=cbax,orientation='horizontal',ticks=[-1,0,1])
    cb.ax.set_xticklabels(['inward','0','outward'],fontsize=9,color='#64777a'); cb.outline.set_visible(False)
    fig.text(.735,.19,'Unequal arches cross the surface\nat different stages. Each crossing\ncreates a signed radial-field patch.',fontsize=10,color='#60777b',linespacing=1.6)
    fig.text(.045,.12,'COHERENT SUBSURFACE FIELD',fontsize=10,color='#ae7a29',weight='bold')
    fig.text(.36,.12,'EMERGED FIELD',fontsize=10,color='#087e91',weight='bold')
    fig.text(.045,.065,'Emergence progression',fontsize=10,color='#60777b')
    bar=fig.add_axes([.22,.069,.46,.008]); bar.set_xlim(0,1); bar.axhspan(0,1,color='#dedfd7'); bar.axvspan(0,progress,color='#087e91'); bar.axis('off')
    fig.text(.735,.065,'Zhuo et al. 2026 · ApJL 1013, L5',fontsize=9,color='#60777b')
    fig.text(.045,.025,'Illustrative geometry · normalized field · not an MHD simulation or an observed magnetogram',fontsize=9,color='#8a9290')
    fig.canvas.draw(); im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()); plt.close(fig)
    return im


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    dest=OUTPUT_DIR/'multiarched_emergence.gif'
    if dest.exists() and not OVERWRITE_OUTPUT: raise FileExistsError(dest)
    xx,yy=np.meshgrid(np.linspace(-5.7,5.7,82),np.linspace(-3.3,3.3,51))
    scale=max(np.max(np.abs(system_radial_field(lift,xx,yy))) for lift in np.linspace(*LIFT_RANGE,12))
    if PREVIEW_ONLY:
        frame(LIFT_RANGE[1],1.0,scale).save(OUTPUT_DIR/'multiarched_emergence_preview.png'); return
    images=[]
    for i in range(FRAME_COUNT):
        progress=i/(FRAME_COUNT-1)
        images.append(frame(LIFT_RANGE[0]+progress*(LIFT_RANGE[1]-LIFT_RANGE[0]),progress,scale))
        if i%10==0: print(f'Rendered {i+1}/{FRAME_COUNT}',flush=True)
    # Hold the final state and fade to the initial state without implying sinking.
    durations=[FRAME_DURATION_MS]*len(images); durations[-1]=1800
    images[-1].save(OUTPUT_DIR/'multiarched_emergence_preview.png')
    for alpha in np.linspace(.1,1,10):
        images.append(Image.blend(images[FRAME_COUNT-1],images[0],float(alpha))); durations.append(60)
    durations[-1]=800
    palette=images[FRAME_COUNT//2].quantize(colors=256)
    indexed=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in images]
    indexed[0].save(dest,save_all=True,append_images=indexed[1:],duration=durations,loop=0,optimize=False,disposal=2)
    print(f'Saved {dest} ({dest.stat().st_size/1e6:.2f} MB)',flush=True)


if __name__=='__main__': main()
