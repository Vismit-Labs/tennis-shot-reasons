from cam import *; import json
A=lambda X,Y:(X/2.2,Y/2.2+380); B=lambda X,Y:(X/2.2+60,Y/2.2+560); H=11.885; D=5.485; S=4.115; V=6.4
E=[(-D,-H,0,A(1041,143)),(D,-H,0,A(1467,397)),(-S,-H,0,A(1085,175)),(S,-H,0,A(1408,365)),(-S,-V,0,A(820,277)),(S,-V,0,A(1122,481)),(0,-V,0,A(962,377)),(-S,V,0,A(97,545)),(S,V,0,A(370,797)),(0,V,0,A(231,661)),(D,H,0,A(38,1006)),(-6.4,0,1.07,A(393,290)),(6.4,0,1.07,A(858,643)),(-6.4,0,0,A(398,350)),(6.4,0,0,A(862,704))]
W=[(-D,H,0,B(66,787)),(-S,H,0,B(123,847)),(0,H,0,B(296,1043)),(S,H,0,B(490,1266)),(D,H,0,B(556,1345)),(-S,V,0,B(520,663)),(0,V,0,B(705,838)),(S,V,0,B(906,1036)),(-D,-H,0,B(1529,119)),(-S,-H,0,B(1592,158)),(0,-H,0,B(1804,290)),(-S,-V,0,B(1307,295)),(0,-V,0,B(1505,436)),(-6.4,0,1.07,B(823,322)),(-6.4,0,0,B(824,386)),(6.4,0,1.07,B(1478,840)),(6.4,0,0,B(1478,887))]
def solve():
    size=(899,1599); best=None
    def res(p):
        c=Cam(p[:8],size); gap=p[8]; X=[(x-gap,y,z) for x,z,y,_ in E]+[(x,y,z) for x,z,y,_ in W]; U=np.array([q[3] for q in E+W]); return np.r_[(c.project(X)-U).ravel(),p[1]*50]
    for f in (1100,1600,2200):
        for eye in ((30,45,25),(22,40,30),(35,55,35)):
            e=np.array(eye,float); s=least_squares(res,np.r_[f,0,e,look(e,(-6,0,0)),15],x_scale=[100,.05,5,5,5,.1,.1,.1,1],loss='soft_l1',f_scale=2,max_nfev=600)
            if best is None or s.cost<best[0]: best=(s.cost,s.x,np.sqrt(np.mean(res(s.x)[:-1]**2)))
    return best
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True); c,p,r=solve(); print('rms px %.2f'%r,'f %.0f k %.3f eye'%(p[0],p[1]),p[2:5],'gap %.2f'%p[8]); C=Cam(p[:8],(899,1599)); json.dump(p.tolist(),open('camA.json','w'))
    G=lambda n,uv,y=0:print(f'{n:46s}',C.ground([uv],y)[0][[0,2]])
    G('east kerb, inner edge, north part',A(0,385)); G('east kerb near mast',A(300,290)); G('east kerb near second mast',A(705,150)); G('east kerb at the gate',A(905,60)); G('south-east corner of the ground',A(1120,8))
    G('south kerb a',A(1240,45)); G('south kerb b',A(1560,215)); G('south kerb c',A(1700,300)); G('south kerb d',A(1960,435)); G('south, dark grate',A(1290,85))
    G('tower wall foot a (window)',A(1475,85)); G('tower wall foot b',A(1790,265)); G('tower wall foot c',A(1970,345))
    G('mast E1 foot',A(312,285)); G('mast E2 foot',A(698,150)); G('green bin',A(735,130))
    G('north fence, foot at the hedge',B(75,1450)); G('north fence, left edge of the picture',B(0,1350)); G('hedge north-west corner outer',B(180,1480))
    G('hedge top line a (at 3 m)',B(1100,1075),3.2); G('hedge top line b (at 3 m)',B(1660,815),3.2); G('hedge outer edge top c',B(1230,1290),2.0)
    G('grass strip/building corner top',B(1310,1470),6.8); G('building roof edge far',B(1846,1090),6.8); G('building foot?',(655,1450))
    G('paved walk near edge',(190,1545)); G('paved walk far edge',(500,1330)); G('paved walk east edge at building',(650,1265))
    for n,(lo,hi) in {'mast W1':(B(1108,1068),B(1110,880)),'mast W2':(B(1657,818),B(1672,620))}.items():
        o,d=C.ray([lo,hi]); print(n,'on x=11.3:',[(o+d[i]*((11.3-o[0])/d[i][0])).round(2).tolist() for i in (0,1)],'lamp frame top', (o+C.ray([B(1105,800) if n=='mast W1' else B(1674,545)])[1][0]*((11.0-o[0])/C.ray([B(1105,800) if n=='mast W1' else B(1674,545)])[1][0][0])).round(2))
    for n,(foot,top) in {'mast E1':(A(312,285),A(270,-60)),'mast E2':(A(698,150),A(690,-270))}.items():
        g=C.ground([foot])[0]; o,d=C.ray([top]); t=((g-o)[[0,2]]@d[0][[0,2]])/(d[0][[0,2]]@d[0][[0,2]]); print(n,'top height at that foot',(o+d[0]*t).round(2))
