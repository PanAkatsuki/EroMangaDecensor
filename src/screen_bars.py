"""用亮度上包络找被网点、文字笔画分断的半透明条。"""
from barscan import *


def envelopes(g):
    out=[]
    for size in (3,5):
        st=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        # 闭运算消掉单个网点又不缩进平直边缘。
        bright=cv2.morphologyEx(g,cv2.MORPH_CLOSE,st)
        out.append(cv2.GaussianBlur(bright,(5,5),.8))
    return out


def rects(planes):
    records={}
    for j,g in enumerate(planes):
        for low,high in [(30,171),(39,146),(30,119),(28,92),(62,183)]:
            m=cv2.inRange(g,low,high)
            m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
            contours,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for ct in contours:
                area=cv2.contourArea(ct)
                if area<48:continue
                (x,y),(w,h),a=cv2.minAreaRect(ct)
                if h>w:w,h,a=h,w,a+90
                if h<3 or w<9 or w/h>25 or area<.47*w*h:continue
                z=x+.5,y+.5,w+2.3,h+2.3,a%180
                records.setdefault(tuple(round(q) for q in z),z)
    return np.asarray(list(records.values()),dtype='f')


def upper(g):
    planes=envelopes(g)
    boxes=rects(planes)
    blocks=[]
    for i in range(0,len(boxes),360):
        q=quick(planes[1],boxes[i:i+360])
        for j in range(0,len(q),96):
            z=q[j:j+96]
            for _ in range(2):z=profile(planes[1],z,21,True)
            z=z[(z[:,2]>9)&(z[:,3]>4.)]
            if not len(z):continue
            data=assess(planes[1],z,g)
            blocks.append(data)
    return np.vstack(blocks) if blocks else np.zeros((0,34))




def caps(g):
    response=[]
    # 对灰度上限成层的色块，取局部最大值，滤掉原稿黑线和网点。
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    high=cv2.dilate(g,kernel)
    for mx,mn in [(177,83),(148,47),(115,41),(91,34),(192,110)]:
        mask=cv2.inRange(high,mn,mx)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        ct,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for curve in ct:
            area=cv2.contourArea(curve)
            if area<26:continue
            (x,y),(w,h),a=cv2.minAreaRect(curve)
            if h>w:w,h,a=h,w,a+90
            if h<1.7 or w<7 or w>22*h+16 or area<.50*w*h:continue
            response.append((x+.5,y+.5,w+5.5,h+5.5,a%180))
    if not response:return np.zeros((0,34))
    src=cv2.GaussianBlur(g,(5,5),.85)
    plane=cv2.GaussianBlur(cv2.erode(high,kernel),(5,5),.85)
    blocks=[]
    boxes=np.array(response,'f')
    for i in range(0,len(boxes),96):
        z=boxes[i:i+96]
        z=profile(plane,z,21,True)
        z=profile(src,z,21,True)
        blocks.append(assess(src,z,g))
    return np.concatenate(blocks)
