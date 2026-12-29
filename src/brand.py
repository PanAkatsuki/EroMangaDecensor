"""在标题栏和 Windows 图标共用书页形的 M 标识。"""
from pathlib import Path

SHAPES=(
    ('#7ce7d2',((2,4),(8,4),(16,12),(24,4),(30,4),(30,28),(24,28),(24,13),(16,21),(8,13),(8,28),(2,28))),
    ('#38b9ac',((16,12),(24,4),(30,4),(30,28),(24,28),(24,13),(16,21))),
    ('#d9faf4',((11,21),(16,26),(21,21),(21,25),(16,30),(11,25))),
)


def draw(canvas):
    for color,points in SHAPES:
        canvas.create_polygon(*[v for p in points for v in p],fill=color)


def icon():
    from PIL import Image,ImageDraw
    image=Image.new('RGBA',(1024,1024))
    pen=ImageDraw.Draw(image)
    pen.rounded_rectangle((0,0,1023,1023),radius=200,fill='#101a24')
    for color,points in SHAPES:
        pen.polygon([(128+x*24,108+y*24) for x,y in points],fill=color)
    image.save(Path(__file__).with_name('app.ico'),format='ICO',
               sizes=[(k,k) for k in (16,20,24,32,40,48,64,96,128,256)])


if __name__=='__main__':
    icon()
