from upvindex import *
import subprocess
def fetch(k,r,margin=1300000):
 offset,want,n,m,crc=r
 dest=Path('modera')/Path(k).name
 if dest.exists() and zlib.crc32(dest.read_bytes())==crc: return
 if offset==72:
  payload=Path('upv_0.1.uff').read_bytes()
 else:
  start=round(offset*2512800913/2513072005)-margin
  end=start+want+margin*2
  url='https://zenodo.org/api/records/17457069/files/experimental_data.zip/content'
  b=subprocess.check_output(['curl','-sfLS','--max-time','55','--max-filesize',str(end-start+5),'--range',f'{start}-{end}',url])
  s,skip=decode_part(b)
  j=s.find(k.encode())-30
  if j<0:print('no match',k,s.find(b'HunterMini'),s[-60:]);return
  h,*_=head(s,j)
  print('offset',j-margin, 'skip',skip)
  payload=zlib.decompress(s[h:h+want],wbits=-15)
 assert n==len(payload) and zlib.crc32(payload)==crc
 dest.write_bytes(payload)
 print(k,n,'CRC ok',flush=True)
if __name__=='__main__':
 Path('modera').mkdir(exist_ok=True)
 for k,r in sorted(zipindex().items(),reverse=True):
  if '0.1_0.1_0.1_0.1' in k or '0_0_0_0' in k:
   try:fetch(k,r)
   except Exception as e: print(k,e,flush=True)
