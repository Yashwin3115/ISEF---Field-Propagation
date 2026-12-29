import silent,sys
r={'mono':None,'a':(7.5,10),'b':(15,20),'c':(30,36)}[sys.argv[1]]
print(sys.argv[1],silent.thr(r),flush=True)
