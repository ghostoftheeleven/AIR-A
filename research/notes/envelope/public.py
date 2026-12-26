import os,sys,requests,concurrent.futures
def getpair(pair):
 f,url=pair
 if os.path.exists(f): return
 try:
  r=requests.get(url,timeout=24)
  print(f,r.status_code,r.url,len(r.content),r.headers.get('content-type',''))
  if r.status_code==200:
   open(f,'wb').write(r.content)
   with open('catalog.tsv','a') as h:h.write(f+'\t'+url+'\n')
 except Exception as e:print(f,e)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(getpair,zip(sys.argv[1::2],sys.argv[2::2])))
