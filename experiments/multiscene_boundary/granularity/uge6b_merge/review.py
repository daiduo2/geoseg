"""Inspect the footprints of small components introduced by the accepted local refinement."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import label
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_lab import OUT, edge_image, dump

HERE = Path(__file__).resolve().parent
PARENT = OUT.parent / "independent_01"
BOX = (445, 68, 710, 123)


def read():
    with np.load(PARENT / "accepted.npz") as data:
        base, before, pal = (data[k] for k in ("baseline", "round1", "palette"))
    rgb = np.array(Image.open(OUT / "uge6b/input.png").convert("RGB"))
    cc = label(before, connectivity=1, background=-1)
    old = label(base, connectivity=1, background=-1)
    areas = np.bincount(cc.ravel())
    old_areas = np.bincount(old.ravel())
    rows = []
    for i in np.flatnonzero((areas > 0) & (areas < 16)):
        yy, xx = np.where(cc == i)
        owner, = np.unique(old[yy,xx])
        if old_areas[owner] == areas[i]:
            continue
        region = cc == i
        around = ndi.binary_dilation(region) & ~region
        vals, counts = np.unique(before[around],return_counts=True)
        rows.append(dict(id=int(i),parent_cc=int(owner),area=int(areas[i]),code=int(before[yy[0],xx[0]]),
                         xy=[int(xx[0]),int(yy[0])],bounds=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                         neighbours=dict(zip(map(int,vals),map(int,counts)))))
    return rgb, base, before, pal, cc, rows


def cards():
    rgb, _, _, _, cc, rows = read()
    for page in range((len(rows)+29)//30):
        batch=rows[30*page:30*page+30]
        sheet=Image.new("RGB",(825,((len(batch)+4)//5)*94),"white")
        pen=ImageDraw.Draw(sheet)
        for n,row in enumerate(batch):
            l,t,r,b=row["bounds"]
            x=(l+r-1)//2; y=(t+b-1)//2
            x0=min(max(0,x-12),rgb.shape[1]-25); y0=y-12
            scope=np.s_[y0:y0+25,x0:x0+25]
            crop=rgb[scope].copy()
            mapped=crop.copy()
            mapped[cc[scope]==row["id"]]=[255,0,210]
            dx=n%5*165;dy=n//5*94
            pen.text((dx,dy),f"{row['id']}  {l},{t}   {row['area']}px",fill="black")
            for col, tile in enumerate([crop,mapped]):
                sheet.paste(Image.fromarray(tile).resize((75,75),Image.Resampling.NEAREST),(dx+col*79,dy+15))
        sheet.save(HERE/f"review_{page+1}.png")
    print("new tiny:",len(rows))
    for row in rows:
        print(row["id"],row["area"],row["code"], row["neighbours"], row["xy"])


if __name__=="__main__":
    cards()
