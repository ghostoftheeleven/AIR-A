"""AIR-A: arithmetic ranges, not a tested design. Masses in g, electrical energy in Wh, input in W."""
cam = {'Seeed':4.47+1.2+3.0, 'Atom':7.3+6.5}
ctrl = 2.2+.7+.5+.8
rx=.46
for model, media in cam.items():
  board=media+ctrl+rx
  print(model, 'without ELRS',round(board-rx,2), 'inc ELRS',round(board,2))
  for cap,mass in [(180,13),(300,18.4),(350,20),(450,28.2)]:
    print(' 2S', cap,'mAh:', round(board+mass,2),'g; margin to 45 g',round(45-board-mass,2),'g')
rail=5*.4
eff=.90
use=.8
for cap in [.18,.30,.35,.45]:
  E=7.4*cap
  print('2S',cap,'Ah',round(E,2),'Wh:')
  for motors in [0,5,10,4*3.63,20,4*10.34,40]:
    power=motors+rail/eff
    print(' motors',motors,'W / all %.2f W / %.2f A pack / %.2f min' % (power,power/7.4,60*use*E/power))
