import sys, time
sys.path.insert(0, "/workspace/film")
from PIL import Image, ImageDraw, ImageFont
import art
from art import draw_char, street, market, room, lift_hall, corridor, bus_interior, hospital

t0 = time.time()
BW, BH = 1400, 2400
plates = {}
plates["day"] = street((BW, BH), ((198, 214, 212), (240, 230, 208)), [(208, 180, 152), (192, 168, 144), (216, 192, 162)], seed=3, lit=False, lamp=True)
plates["dusk"] = street((BW, BH), ((228, 168, 118), (248, 216, 170)), [(200, 162, 134), (186, 148, 126), (210, 174, 142)], seed=4, lamp=True, sun=(BW * 0.7, BH * 0.30, 60), lit=lambda f, k: (f + k) % 4 == 0)
plates["night"] = street((BW, BH), ((34, 42, 64), (66, 78, 100)), [(100, 96, 100), (88, 84, 90), (108, 100, 100)], seed=5, moon=(BW * 0.72, BH * 0.12, 52), lamp=True, bulbs=3, stars=40, lit=lambda f, k: (f * 2 + k) % 3 == 0)
plates["market"] = market((BW, BH))
plates["lift"] = lift_hall((BW, BH))
plates["corridor"] = corridor((BW, BH))
plates["room"] = room((BW, BH), photo=True, sofa=True, seed=13)
plates["bus"] = bus_interior((BW, BH))
plates["hospital"] = hospital((BW, BH))
print("plates", time.time() - t0)

sheet = Image.new("RGB", (1080, 1920), (255, 255, 255))
sheet.paste(plates["dusk"].crop((160, 200, 160 + 1080, 200 + 1920)), (0, 0))
for i, k in enumerate(["boy", "mother", "brother"]):
    s = draw_char(k, pose="stand", phase=0.1, facing=1, height=780)
    sheet.paste(s, (180 + i * 240, 1700 - s.height + 30), s)
sheet.save("/workspace/film/art/frame_dusk.png")

sheet2 = Image.new("RGB", (2160, 1920 * 2), (255, 255, 255))
for i, k in enumerate(["day", "night", "market", "lift", "corridor", "room", "bus", "hospital"]):
    im = plates[k].crop((160, 240, 160 + 1080, 240 + 1920)).resize((540, 960), Image.LANCZOS)
    sheet2.paste(im, ((i % 4) * 540, (i // 4) * 960))
sheet2.resize((1080, 960), Image.LANCZOS).save("/workspace/film/art/sets.png")

# caption test
cap = Image.new("RGBA", (1080, 260), (0, 0, 0, 0))
dd = ImageDraw.Draw(cap)
f = ImageFont.truetype(art.FONT_CAP, 54)
txt = "الميزان مش بيحسب الخطوات اللي هتمشيها في المستقبل"
w = dd.textlength(txt, font=f, direction="rtl")
dd.text(((1080 + w) / 2, 60), txt, font=f, fill=(250, 244, 230), direction="rtl",
        stroke_width=7, stroke_fill=(20, 16, 12))
cap.save("/workspace/film/art/cap.png")
print("ok", time.time() - t0, w)
