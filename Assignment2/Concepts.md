# Program files:

For Siemens Sinumerik the machine program files are `.MPF` (main program file) and `.SPF` (sub program file) -> an MPF can call an SPF

This programs contains both G-code and ShopMill cycles like: 
- `E_HEAD()`
- `E_CON()`
- `E_MI_CON()`
It can contain also Sinumerik specif instructions like: 
- `$AN_SLTRACE=2` 

When the control executes the ShopMill commands it transform them into G-code blocks. 

# Important blocks from the MPF program file: 

## Q1 – Feed velocity

`N30 E_MI_CON("FR_2T_D4","",1,0.05,2,80,2,66,0,90,-2,90,2,0,0,4,,40,0,5,0.05,0,7.9,16.6,91,,);*RO*` : Path milling cycle (ShopMill). Tool **"FR_2T_D4"** (Ø4 mm end mill, **3 teeth** in the tool table), cutting edge `1` = D1, **F = 0.05 mm/tooth** (`0.05`, unit code `2`), **Vc = 80 m/min** (`80`, unit code `2`), **Z0 = 0** (`0`), **Z1 = −2 mm abs** (`-2`), **DZ = 2 mm** (`2`, single pass), **FZ = 0.05 mm/tooth** (second `0.05`, plunge feed). The other values are internal ShopMill codes (radius compensation off, vertical approach/retract, **machining direction = backward**, lift mode to RP): they are not readable in the file, only in the cycle screen.

→ N = 1000·Vc/(π·D), Vf = fz·Z·N (with D = 4.070 mm of the tool table, as the CNC does).

## Q2 – Trajectories (contour geometry)

`G17 G90 DIAMOF` : **G17** = working plane XY, **G90** = absolute coordinates, DIAMOF = X in radius (default, not relevant for milling).

`G0 X-40 Y-20` : rapid to the **first point of the contour (−40, −20)**.

`G1 X-10` : straight line to **(−10, −20)** (Y unchanged, G1 is modal).

`X10 Y0` : straight line to **(10, 0)**.

`X-10 Y10` : straight line to **(−10, 10)**.

`X-20` : straight line to **(−20, 10)**.

`Y-10` : straight line to **(−20, −10)**.

`G2 X-30 Y0 I=AC(-20) J=AC(0)` : **clockwise arc (G2)** to **(−30, 0)**, centre in absolute coordinates **I = −20, J = 0** → **R = 10 mm**.

`G1 X-50` : straight line to the **last point of the contour (−50, 0)**.

⚠️ Because of **"backward"** in `E_MI_CON`, the machine runs this contour in the **opposite order**: it plunges at (−50, 0), the arc becomes **counter-clockwise**, and it leaves at (−40, −20). The signs of Vx and Vy are those of the reversed path (confirmed by the trace data).

## Q3 – Machine → piece coordinates

`N10 E_HEAD(272113663,,,0,70,63,-8,71,17,5,50,0,1,20,,2,4,6,100,1,0,33279);*RO*` : Program header (ShopMill). Blank **L = 70 mm** (`70`), **W = 63 mm** (`63`), **HA = 0** (`0`, top surface at Z = 0), **HI = −8 mm** (`-8`), **SC = 5 mm** (`5`, safety distance), **RP = 50 mm** (`50`, retraction plane). The **work offset G55**, block centred and down-cut are coded in the other internal values (visible in the header screen).

⚠️ The **values** of G55 and the tool length are **not in the MPF file**. They are in the tables of the machine:
- G55: **X = −279.872, Y = −272.170, Z = −374.244 mm** (work offset table)
- Tool FR_2T_D4: **length L = 184.970 mm**, **Ø 4.070 mm**, **3 teeth** (tool table)

→ X_P = X_M − X_G55, Y_P = Y_M − Y_G55, Z_P = Z_M − Z_G55 − L

## Q4 – Data recording (trace)

`N11 $AN_SLTRACE=2` : sets the system variable that **starts the trace** (recording of programmed position, measured position and spindle power).

`N40 $AN_SLTRACE=1` : **stops the trace**.

`M30` : **end of program**.