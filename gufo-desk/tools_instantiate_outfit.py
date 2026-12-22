"""Instantiate static Outfit weights (400/700/900) from the variable woff2
bundled in the Strata repo, with GDI-friendly name tables. Free OFL font."""
import os
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

# One-shot tool: the variable font comes from a Strata checkout under %TEMP%;
# the committed static weights in fonts/ are what the app actually embeds.
SRC = os.path.expandvars(r"%TEMP%\opencode\strata-niko\terminal\serve\web\fonts\outfit-latin-wght.woff2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
os.makedirs(OUT, exist_ok=True)

# weight -> (filename, subfamily name, bold bit)
TARGETS = {
    400: ("Outfit-Regular.ttf", "Regular", 0),
    700: ("Outfit-Bold.ttf", "Bold", 1),
    900: ("Outfit-Black.ttf", "Black", 1),
}


def set_names(font, family, subfamily):
    n = font["name"]
    for nameID, value in ((1, family), (2, subfamily), (16, family), (17, subfamily),
                          (4, f"{family} {subfamily}".strip()), (6, family.replace(" ", ""))):
        n.setName(value, nameID, 3, 1, 0x409)   # Windows / Unicode BMP / en-US
        n.setName(value, nameID, 1, 0, 0)       # Mac / Roman / English (compat)


for weight, (fname, sub, bold) in TARGETS.items():
    f = TTFont(SRC)
    inst = instantiateVariableFont(f, {"wght": weight}, inplace=False, updateFontNames=False)
    set_names(inst, "Outfit", sub)
    inst["OS/2"].usWeightClass = weight
    # keep panose/weight-class bits consistent
    inst["OS/2"].uxWeight = None
    inst["head"].macStyle = bold
    inst["post"].italicAngle = 0
    # drop variable-table leftovers so GDI treats it as static
    for tag in ("fvar", "gvar", "HVAR", "VARC", "MVAR", "STAT", "avar", "cvar"):
        if tag in inst:
            del inst[tag]
    path = os.path.join(OUT, fname)
    inst.save(path)
    print(f"wrote {path}  weight={weight} sub={sub}")

print("done")
