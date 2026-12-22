"""Image-only exam segmentation. One invocation per ordered batch."""
from pathlib import Path
from hashlib import sha256
from itertools import groupby
from io import BytesIO
from PIL import Image
import numpy as np
import json,re,sys

CACHE=Path(__file__).resolve().parent/'local/ocr_columns_v3'
engine=None

def columns(mask):
    h,w=mask.shape
    sparse=mask.sum(axis=0)<4
    cuts=[0]
    for blank,g in groupby(range(w),key=lambda x:sparse[x]):
        span=list(g)
        if blank and len(span)>w*.009 and span[0]>cuts[-1]+w*.2 and span[-1]<w*.8:
            cuts.append(span[len(span)//2])
    return list(zip(cuts,cuts[1:]+[w]))

def ocr(im):
    global engine
    buf=BytesIO()
    im.save(buf,'PNG')
    data=buf.getvalue()
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/(sha256(data).hexdigest()+'.json')
    if not path.exists():
        from rapidocr_onnxruntime import RapidOCR
        if engine is None:
            engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
        rows,_=engine(data)
        path.write_text(json.dumps(rows or [],ensure_ascii=False),encoding='utf8')
    return json.loads(path.read_text(encoding='utf8'))

def layout(im):
    mask=np.array(im.convert('L'))<170
    for l,r in columns(mask):
        col=im.crop((l,0,r,im.height))
        yield l,r,mask[:,l:r],ocr(col)

def runs(bits):
    for yes,ii in groupby(range(len(bits)),key=lambda i:bool(bits[i])):
        if yes:
            seq=list(ii)
            yield seq[0],seq[-1]+1

def anchors(mask,rows):
    h,w=mask.shape
    markers=[]
    footer=h
    for quad,text,_ in rows:
        x,y=map(int,quad[0])
        s=text.strip()
        if y>.82*h and ('页' in s and '第' in s or (re.fullmatch(r'\d{1,4}',s) and .36*w<x<.65*w and y>.94*h)):
            footer=min(footer,y)
        if x>.24*w: continue
        if re.match(r'^[一二三四五六七八九十]+[、.．]',s):
            markers.append((y,None,x))
        elif m:=re.match(r'^(\d{1,2})[.．、]',s):
            markers.append((y,m[1],x))
    markers.sort(key=lambda z:z[0])
    starts=[j for j,e in enumerate(markers) if e[1]=='1']
    if starts: markers=markers[starts[-1]:]
    numbered=[e for e in markers if e[1]]
    if not numbered: return [],h,0
    font=int(np.median([abs(b[3][1]-b[0][1]) for b,t,c in rows if len(t)>2]))
    # If numbers skip, probe aligned glyphs in the number gutter. Confirm with local OCR.
    for (y,q,x),(ny,nq,nx) in zip(numbered,numbered[1:]):
        if not 1<int(nq)-int(q)<=4: continue
        left=max(0,min(x,nx)-font//4)
        strip=mask[:,left:max(x,nx)+int(.85*font)]
        for top,end in runs(strip.any(axis=1)):
            if top<y+font or top>=ny-font//2 or not .35*font<end-top<1.45*font:continue
            a=max(0,top-font//2)
            sub=mask[a:end+font//2,left:min(w,left+font*11)]
            roi=Image.fromarray((~sub).astype('uint8')*255).convert('RGB')
            lines=ocr(roi.resize((roi.width*2,roi.height*2)))
            for b,t,c in lines:
                if b[0][0]>font or c<0.8: continue
                hit=re.match(r'^(\d{1,2})(?:[.．、]|$)',t.strip())
                if hit and int(q)<int(hit[1])<int(nq) and not any(v==hit[1] and y<z<ny for z,v,_ in markers):
                    markers.append((top,hit[1],left))
                    break
    return sorted(markers,key=lambda z:z[0]),footer,font

def boundary(mask,y,font):
    # Use the same cut for both neighbors. Keep raised fractions with their line.
    if y==len(mask):return y
    a=max(0,y-2*font)
    b=min(len(mask),y+int(.3*font))
    ink=mask[a:b].sum(axis=1)
    gaps=[(a+i,a+j) for i,j in runs(ink==0) if j-i>=2]
    if gaps:
        start,end=gaps[-1]
        return (start+end)//2
    # Overlapping vertical extents: minimize ink near the number baseline.
    floor=max(0,y-font//2)
    return floor+int(mask[floor:b].sum(axis=1).argmin())

def split(paths):
    """Only ordered image pixels enter inference. Question IDs are local to this call."""
    questions=[]
    for page,path in enumerate(paths,1):
        with Image.open(path) as im:
            for col,(l,r,mask,rows) in enumerate(layout(im),1):
                markers,footer,font=anchors(mask,rows)
                if not markers:continue
                edges=[]
                for y,q,x in markers:
                    cut=boundary(mask,y,font)
                    # A section title can end alongside the numerator on the next line.
                    if q and any(re.match(r'^[一二三四五六七八九十]+[、.．]',s)
                                 and cut<=b[2][1] and 0<y-b[0][1]<2*font for b,s,_ in rows):
                        left=mask[:y+1,:x+font*4]
                        active=np.flatnonzero(left.any(axis=1))
                        if len(active):cut=max(cut,int(active[-1])+1)
                    edges.append((cut,q))
                edges.append((boundary(mask,footer,font),None))
                prev=questions[-1] if questions else None
                if prev and edges[0][1] and int(edges[0][1])==int(prev['number'])+1:
                    edges.insert(0,(0,'continue'))
                for (top,num),(bot,_) in zip(edges,edges[1:]):
                    if not num or top>=bot:continue
                    yy,xx=np.nonzero(mask[top:bot])
                    if not len(xx):continue
                    if num=='continue':
                        if yy.max()-yy.min()<font or len(xx)<font*2:continue
                    else:
                        questions.append(dict(id=len(questions)+1,number=num,fragments=[]))
                    box=[max(l,l+int(xx.min())-4),max(top,top+int(yy.min())-3),
                         min(r,l+int(xx.max())+5),min(bot,top+int(yy.max())+4)]
                    questions[-1]['fragments'].append(dict(page=page,column=col,bbox=box))
    return questions

if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('python split_images.py page1.jpg [page2.jpg ...]')
    print(json.dumps(dict(questions=split(sys.argv[1:])),ensure_ascii=False,indent=2))
