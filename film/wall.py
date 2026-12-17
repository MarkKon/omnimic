"""Display illustrations only. Run with uv run --no-project --with numpy --with scipy --with pillow python wall.py"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter as blur
from scipy.spatial import cKDTree
from PIL import Image, ImageOps

here = Path(__file__).resolve().parent
out = here / 'assets/wall'
out.mkdir(exist_ok=True)
rng = np.random.default_rng(38017)
rand = rng.uniform
shape = (200, 444)
y, x = np.indices(shape, dtype=float)
x -= 222
y -= 100
r = np.hypot(x, y)
records = []
order = ['Microspheres', 'Grain map', 'Moiré lattice', 'Rod bacteria', 'Powder diffraction', 'Microtubules', 'Pollen grains', 'Honeycomb lattice', 'Vesicles', 'AFM height', 'Nanowires', 'Red blood cells', 'Convergent beam', 'Cell junctions', 'Magnetic domains', 'Virus particles', 'Electron hologram', 'Cell nuclei', 'Quasicrystal', 'Mineral grains', 'Silicon pillars', 'Bacterial cryo-EM', 'Atomic lattice', 'Phase map', 'Thon rings', 'Lithography mask', 'Nanoparticles', 'Chromatin', 'Surface terraces', 'Kikuchi bands', 'Domain walls', 'Ion impacts', 'Surface pits', 'Fracture network', 'Astigmatic probe', 'Particle clusters', 'Twinned grains', 'Nanopores', 'Focal adhesions', 'Collagen fibers', 'Nanocrystals', 'Spherulites', 'Fibril network', 'Phase contrast']

def field(s=0):
    a = blur(rng.normal(size=shape), s)
    return a / a.std()

def tile(label, a, src=None, real=False):
    lo, hi = np.percentile(a, [.3, 99.8])
    im = Image.fromarray((12 + 224*np.clip((a-lo)/(hi-lo), 0, 1)).astype('uint8'))
    im = ImageOps.fit(im, shape[::-1], Image.Resampling.LANCZOS, centering=(.5, 1 if real else .5))
    key = f'wall{order.index(label):02}'
    im.save(out / (key+'.jpg'), quality=86, optimize=True)
    records.append(dict(key=key, label=label, kind='real' if real else 'simulated',
                        source=src or 'wall.py, NumPy/SciPy illustration of '+label.lower()))

def cached(label, name, real=False):
    path = '~/.cache/omnimic/examples/'+name+'.npy'
    tile(label, np.load(Path(path).expanduser()).astype(float), src=path, real=real)

def grains(n):
    return cKDTree(rand([-230,-110],[230,110],(n,2))).query(np.stack([x,y],-1),k=2)

def spots(n, s):
    a = np.zeros(shape)
    np.add.at(a, (rng.integers(200,size=n),rng.integers(444,size=n)), rand(.2,1,n))
    return blur(a,s)

def particles(n, size, mode):
    a = np.zeros(shape)
    for u,v in rand([-230,-105],[230,105],(n,2)):
        b = rand(.42,1)*size
        d = np.hypot(x-u,y-v)/b
        z = np.sqrt(np.maximum(0,1-d*d))
        if mode=='sem':
            a = np.where(d<1, .6+.3*(v-y)/b+.35*d**6, a)
        elif mode=='vesicle':
            a += np.exp(-((d-1)*15)**2)+.55*np.exp(-((d-.84)*17)**2)
        else:
            a += z
    return blur(a,1)+.055*field()+.035*field(10)

def fibers(n, w, bend):
    a = np.zeros(shape)
    for angle in rand(0,np.pi,n):
        u,v = x*np.cos(angle)+y*np.sin(angle), y*np.cos(angle)-x*np.sin(angle)
        d = abs(u+rand(-200,200)+bend*np.sin(.023*v+rand(0,6)))/rand(.4*w,w)
        a = np.where(d<1, (.45+.55*np.sqrt(np.maximum(0,1-d*d)))*rand(.55,1),a)
    return blur(a,.8)+.045*field()

def wave(a, period):
    return 2*np.pi*(x*np.cos(a)+y*np.sin(a))/period

def diffraction(n, step):
    a = np.zeros(shape)
    for i in range(-9,10):
        for j in range(-6,7):
            u,v = x-step*(i+j*.35),y-step*(j-i*.16)
            d = np.hypot(u,v)
            a += (1/(1+.08*(i*i+j*j)))*np.where(d<n,.72+.28*np.cos(.6*u+.18*v+i*j),0)
    return blur(a,1)**.55+.02*field()

# Put high-contrast, distinct subjects in the first two rings around the overview.
tile('Electron hologram', np.cos(wave(.32,8)+4*field(25))+.18*field())
tile('Silicon pillars',np.tanh(5*(np.cos(wave(.4,34))+np.cos(wave(.4+np.pi/2,34))-1))+.08*field())
tile('Magnetic domains',np.tanh(3*field(6))+.15*field())
tile('Nanowires',fibers(32,6,0))
d,k=grains(81)
tile('Grain map', rand(.1,1,81)[k[:,:,0]]*(1-.55*np.exp(-np.diff(d)[:,:,0]**2))+.025*field())
tile('Vesicles',-particles(21,37,'vesicle'))
tile('Moiré lattice',sum(np.cos(wave(i*np.pi/3+a,8)) for i in range(3) for a in (0,.12)))
tile('AFM height',np.round(field(33)*3)+.07*field())
cached('Bacterial cryo-EM','bacteria_3',True)
tile('Convergent beam',diffraction(13,37))
a=field(8)
tile('Microtubules',fibers(61,1.8,24))
cached('Atomic lattice','lattice_60')
tile('Microspheres',particles(58,27,'sem'))
tile('Phase map',np.angle(np.exp(1j*(field(38)*4+wave(.85,120))))+.1*field())
a=field(1)
tile('Thon rings',abs(a*np.sin(.0019*r*r+.0004*x*y))**.45)
d,k=grains(44)
tile('Cell junctions',np.exp(-.05*np.diff(d)[:,:,0]**2)*(.9+.16*field(4))+.09*field())
tile('Lithography mask',blur((field(1)[::14,::14]>0).repeat(14,0).repeat(14,1)[:200,:444].astype(float),2)+.04*field())
tile('Nanoparticles',-particles(96,14,'tem'))
a=sum(np.cos(wave(i*np.pi/5,21)) for i in range(5))
tile('Quasicrystal',np.exp(.85*a))
a=field(24)
tile('Chromatin',np.maximum(0,field(19)+.6)**.6*(.7+.2*field(2))+.05*field())
a=field(10)
tile('Surface terraces',np.gradient(blur(np.round(a*2),1),axis=0)+.04*field())
a=np.zeros(shape)
for i in range(7):
    u=wave(i*np.pi/7,190)+rand(-3,3)
    a+=np.tanh(8*(u+.48)) - np.tanh(8*(u-.48))+.55*np.exp(-100*(u-.5)**2)
tile('Kikuchi bands',a+.095*field())
a=field(16)
tile('Domain walls',np.exp(-40*a*a)+.08*field())
tile('Honeycomb lattice',np.exp(-2*(1.5+sum(np.cos(wave(i*np.pi/3,23)) for i in range(3))))+.035*field())
tile('Ion impacts',spots(4800,.78)*(.35+np.maximum(0,field(20))))
# Extra rows: biological structures, surfaces, reciprocal-space patterns and optics.
def cells(n, mode):
    a=np.zeros(shape)
    for u,v in rand([-230,-100],[230,100],(n,2)):
        b=rand(.55,1.3)
        theta=rand(0,6.28)
        X=((x-u)*np.cos(theta)+(y-v)*np.sin(theta))/b
        Y=((y-v)*np.cos(theta)-(x-u)*np.sin(theta))/b
        d=np.hypot(X,Y)
        if mode=='blood':
            z=np.hypot(X,Y*1.25)
            a=np.where(z<27,.32+.44*np.exp(-((z-19)/6)**2)+Y/105,a)
        if mode=='rods':
            z=np.hypot(np.maximum(abs(X)-17,0),Y+.009*X**2)
            a+=.6*np.exp(-(z/8)**6)+.55*np.exp(-((z-8)/1.8)**2)
        if mode=='nuclei':
            a+=np.exp(-(np.hypot(X,Y*1.4)/21)**6)
        if mode=='pollen':
            z=d+1.6*np.sin(23*np.arctan2(Y,X))
            a=np.where(z<33,.35+.35*np.sin(.58*d)**4+.25*np.cos(23*np.arctan2(Y,X))+Y/90,a)
        if mode=='virus':
            z=d+2*np.sin(18*np.arctan2(Y,X))
            a+=np.exp(-((z-20)/2)**2)+.55*np.exp(-((d-15)/2)**2)+.35*(d<14)
    return blur(a,.85)*(.9+.12*field(1.7))+.04*field()+.05*field(15)

def relief(h):
    dy,dx=np.gradient(h)
    return (.8+dx-.5*dy)/np.sqrt(1+dx**2+dy**2)+.05*field()

tile('Red blood cells',cells(38,'blood'))
a=np.zeros(shape)
for radius in [37,44,63,76,88,108,124,145,151]:
    a+=np.exp(-((r-radius)/1.55)**2)*(.6+np.maximum(0,field(2)))
tile('Powder diffraction',a**.52+.04*field())
tile('Surface pits',relief(-8*np.maximum(0,field(7)-.45)))
tile('Cell nuclei',cells(32,'nuclei')*(1+.25*field(3)))
d,k=grains(190)
tile('Fracture network',-np.exp(-np.diff(d)[:,:,0]**2)+.12*field()+.17*field(17))
tile('Virus particles',-cells(19,'virus'))
tile('Astigmatic probe',np.log1p(1e-4*abs(np.fft.fftshift(np.fft.fft2((r<83)*np.exp(1j*(.006*x*y+.0000012*r**4)))))**2))
a=field(8)
tile('Particle clusters',np.log1p(2000*spots(9000,.9))*np.exp(-abs(a))+.1*field())
tile('Pollen grains',cells(17,'pollen'))
tile('Rod bacteria',cells(29,'rods'))
d,k=grains(22)
tile('Twinned grains',np.tanh(2*np.sin(wave(rand(0,3,22)[k[:,:,0]],17)))+.35*field()+.3*field(21))
tile('Nanopores',relief(-16*blur((spots(125,3)>.002).astype(float),1.8)))
tile('Mineral grains',relief(1.45*d[:,:,0]+field(3)))
tile('Focal adhesions',np.sqrt(blur(spots(220,1),(1,5)))+.007*field())
tile('Collagen fibers',np.cos(wave(.46,6)+field(27)*3)*(.5+.18*field(7))+.21*field()+.35*field(22))
tile('Nanocrystals',np.minimum(1,particles(43,24,'tem'))*(1+.3*np.cos(wave(.99,6)))+.08*field())
d,k=grains(51)
tile('Spherulites',np.sin(d[:,:,0]*.47)+.4*np.cos(d[:,:,0]*1.3)+.2*field())
tile('Fibril network',-fibers(48,2,14)+.13*field())
tile('Phase contrast',np.gradient(particles(32,26,'tem'),axis=1)*4+.08*field())
records.sort(key=lambda r:r['key'])
assert len(records)==len(order)
(out/'sources.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
