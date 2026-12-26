from math import hypot,asin,sqrt
s=hypot(.71,.49)*.675
R=.675*.58
l=R*asin(R/s)+sqrt(s*s-R*R)
for L in s,l:
 for awg,k,r in [(26,1.81,.149),(28,1.15,.244)]:
  m=(2*k+.93)*4*L
  print(f'arm length {L:.4f} m, gauge {awg}, cable {m:.3f} g, A300 {31.73+m:.3f}g, B300 {36.86+m:.3f}g; max R at 20C {2*L*r:.3f} ohm per arm, drop per arm at 1.4 A {2*L*r*1.4:.3f}V, heat one arm {2*L*r*1.4**2:.3f}W')
# Alternative 4-in-1 controller, including 4 ESC, motor lead 0.15 m already counted in motor mass.
for k in 1.81,1.15:
    m=4*3*(l-.15)*k
    print(f'Star-connected 3-phase extension nominal mass at {k} g/m, {m:.2f} g, XIAO GOKU plus 2S 300 = {32.47+m:.2f} g')
