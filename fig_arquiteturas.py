# -*- coding: utf-8 -*-
# One figure per architecture, WellNet style (isometric blocks, horizontal/vertical connectors). 119 mm wide, 8 pt text.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
import sys
LANG = sys.argv[sys.argv.index("--lang")+1] if "--lang" in sys.argv else "pt"   # --lang pt|en (en writes to overleaf_en/figuras and only generates the hybrid figure)
PASTA = "overleaf_en" if LANG == "en" else "overleaf_pt"
_EN = {"Imagem de ultrassom":"Ultrasound image","Extrator ViT-tiny":"ViT-tiny extractor","Congelado":"Frozen",
 "trechos, posições, blocos 1 a 9\n4 189 440 parâmetros":"patches, positions, blocks 1 to 9\n4,189,440 parameters",
 "Treinável":"Trainable","blocos 10 a 12 e norma final\n1 334 976 parâmetros":"blocks 10 to 12 and final norm\n1,334,976 parameters",
 "Vetor de atributos":"Feature vector","192 dimensões":"192 dimensions","Módulo clássico":"Classical module","Módulo quântico":"Quantum module",
 "Camada densa":"Dense layer","Linear 192 → 32 e ReLU\n6 176 parâmetros":"Linear 192 → 32 and ReLU\n6,176 parameters",
 "Fusão":"Fusion","Linear 32 → 2 e softmax":"Linear 32 → 2 and softmax","66 parâmetros":"66 parameters",
 "Redução e codificação":"Reduce and encode","Linear 192 → 6, π·tanh\n1 158 parâmetros":"Linear 192 → 6, π·tanh\n1,158 parameters",
 "Circuito QCNN":"QCNN circuit","6 qubits\n25 parâmetros":"6 qubits\n25 parameters","Leitura de ⟨Z₀⟩":"Readout of ⟨Z₀⟩",
 "Clássico treinável":"Trainable classical","Circuito quântico":"Quantum circuit","Leitura e projeção":"Readout and projection"}
def TR(t): return _EN.get(t, t) if (LANG == "en" and t is not None) else t
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 8, "mathtext.default": "regular"})
DX, DY = 0.30, 0.24
AZ=(0.161,0.325,0.514); LA=(0.788,0.494,0.153); VM=(0.671,0.192,0.161); RX=(0.478,0.204,0.518); CZ=(0.45,0.47,0.50); TQ=(0.157,0.494,0.478); CL=(0.80,0.82,0.85)
def claro(c,f=0.35): return tuple(v+(1-v)*f for v in c)
def escuro(c,f=0.28): return tuple(v*(1-f) for v in c)
class Fig:
    def __init__(s): s.itens=[]
    def caixa(s,x,y,w,h,cor,t,sp=None,tc="white",ls="-"): s.itens.append(("c",x,y,w,h,cor,TR(t),TR(sp),tc,ls))
    def seta(s,a,b): s.itens.append(("s",a,b))
    def lin(s,a,b): s.itens.append(("l",a,b))
    def jun(s,p): s.itens.append(("j",p))
    def mar(s,x,y,l): s.itens.append(("m",x,y,l))
    def moldura(s,x,y,w,h,t,cor="#B0281A",tx=None): s.itens.append(("f",x,y,w,h,TR(t),cor,tx))
    def chave(s,x,y,cor,t): s.itens.append(("k",x,y,cor,TR(t)))
    def salvar(s,nome):
        ys=[]
        for it in s.itens:
            if it[0]=="c": ys+= [it[2], it[2]+it[4]+DY]
            if it[0]=="f": ys+=[it[2], it[2]+it[4]]
            if it[0]=="k": ys+=[it[2]-0.2, it[2]+0.6]
        y0,y1=min(ys)-0.3,max(ys)+0.3
        fig,ax=plt.subplots(figsize=(4.69,(y1-y0)*4.69/16.6)); ax.set_xlim(-0.7,15.9); ax.set_ylim(y0,y1); ax.axis("off")
        for it in s.itens:
            k=it[0]
            if k=="c":
                _,x,y,w,h,cor,t,sp,tc,ls=it
                ec="black"; 
                ax.add_patch(Rectangle((x,y),w,h,fc=cor,ec=ec,lw=1.0,ls=ls,zorder=3))
                ax.add_patch(Polygon([(x,y+h),(x+DX,y+h+DY),(x+w+DX,y+h+DY),(x+w,y+h)],closed=True,fc=claro(cor),ec=ec,lw=0.9,ls=ls,zorder=3))
                ax.add_patch(Polygon([(x+w,y),(x+w,y+h),(x+w+DX,y+h+DY),(x+w+DX,y+DY)],closed=True,fc=escuro(cor),ec=ec,lw=0.9,ls=ls,zorder=3))
                ax.text(x+w/2+DX/2,y+h*((0.74 if "\n" in (sp or "") else 0.68) if sp else 0.5),t,ha="center",va="center",fontsize=8,fontweight="bold",color=tc,zorder=5)
                if sp: ax.text(x+w/2+DX/2,y+h*(0.30 if "\n" not in sp else 0.33),sp,ha="center",va="center",fontsize=7.5,color=tc,zorder=5,linespacing=1.25)
            elif k=="s": ax.add_patch(FancyArrowPatch(it[1],it[2],arrowstyle="-|>",mutation_scale=8,lw=1.2,color="black",zorder=4,shrinkA=0,shrinkB=0))
            elif k=="l": ax.plot([it[1][0],it[2][0]],[it[1][1],it[2][1]],color="black",lw=1.2,zorder=4,solid_capstyle="butt")
            elif k=="j": ax.add_patch(plt.Circle(it[1],0.07,fc="black",zorder=5))
            elif k=="m": ax.text(it[1],it[2],it[3],ha="center",va="center",color="white",fontsize=8,fontweight="bold",zorder=8,bbox=dict(boxstyle="circle,pad=0.28",fc="#111",ec="#111"))
            elif k=="f":
                _,x,y,w,h,t,cor,tx=it
                ax.add_patch(Rectangle((x,y),w,h,fc="none",ec=cor,lw=1.2,ls=(0,(5,3)),zorder=2))
                if tx is None: ax.text(x+w/2,y+h-0.15,t,ha="center",va="top",fontsize=8,fontweight="bold",color=cor,style="italic",zorder=5)
                else: ax.text(tx,y+h-0.15,t,ha="left",va="top",fontsize=8,fontweight="bold",color=cor,style="italic",zorder=5)
            elif k=="k":
                _,x,y,cor,t=it
                ax.add_patch(Rectangle((x,y),0.55,0.42,fc=cor,ec="black",lw=0.7,zorder=3)); ax.text(x+0.8,y+0.21,t,ha="left",va="center",fontsize=7.5,color="black",zorder=5)
        fig.savefig(f"{PASTA}/figuras/{nome}.pdf",bbox_inches="tight",pad_inches=0.05); fig.savefig(f"{PASTA}/figuras/{nome}.png",dpi=200,bbox_inches="tight",pad_inches=0.05); plt.close(fig)
cx=7.7; xc,xq=3.35,12.05
def cen(w): return cx-(w+DX)/2
def topo(f):
    """Image + ViT-tiny extractor + feature vector. Returns the y coordinate of the vector base (origin y=0)."""
    f.caixa(cen(7.2),10.0,7.2,1.5,AZ,"Imagem de ultrassom","224 × 224 pixels"); f.seta((cx,10.0),(cx,9.1))
    f.moldura(cen(10.0),2.2,10.0,6.9,"Extrator ViT-tiny")
    f.caixa(cen(8.4),5.9,8.4,2.0,CZ,"Congelado","trechos, posições, blocos 1 a 9\n4 189 440 parâmetros")
    f.caixa(cen(8.4),2.9,8.4,2.0,AZ,"Treinável","blocos 10 a 12 e norma final\n1 334 976 parâmetros")
    f.seta((cx,5.9),(cx,5.2)); f.seta((cx,2.2),(cx,1.45))
    f.caixa(cen(5.6),0.0,5.6,1.2,AZ,"Vetor de atributos","192 dimensões")
    return 0.0
def so_classico(f,y0,blocos):
    """Single central column (models without a quantum module)."""
    f.seta((cx,y0),(cx,y0-0.55)); y=y0-0.55
    for i,(t,sp,cor) in enumerate(blocos):
        h=1.9; y-=h+DY; f.caixa(cen(7.2),y,7.2,h,cor,t,sp)
        if i<len(blocos)-1: f.seta((cx,y),(cx,y-0.5)); y-=0.5
    return f
def hibrido(f,y0,qb,cl=("Camada densa","Linear 192 → 32 e ReLU\n6 176 parâmetros",AZ),fusao="soma",marc=True):
    yb=y0-0.55; f.lin((cx,y0),(cx,yb)); f.jun((cx,yb)); f.lin((xc,yb),(xq,yb))
    ftop=yb-0.55; f.seta((xc,yb),(xc,ftop)); f.seta((xq,yb),(xq,ftop))
    top=ftop-0.8
    y=top-DY-0.1; 
    for i,(t,sp,cor) in enumerate(qb):
        h=1.9 if i==0 else 1.8; y-=h; f.caixa(xq-(6.0+DX)/2,y,6.0,h,cor,t,sp)
        if i<len(qb)-1: f.seta((xq,y),(xq,y-DY-0.5)); y-=DY+0.6
    ybq=y
    hc=2.3; fb=ybq-0.35; yc=(fb+(top-0.1))/2-hc/2-DY/2; f.caixa(xc-(6.0+DX)/2,yc,6.0,hc,cl[2],cl[0],cl[1],tc=("#333" if cl[2]==CL else "white"))
    fb=ybq-0.35; fw=6.0+DX+0.7; fh=ftop-fb
    f.moldura(xc-(6.0+DX)/2-0.35,fb,fw,fh,"Módulo clássico","#2A5483",xc-(6.0+DX)/2+0.9)
    f.moldura(xq-(6.0+DX)/2-0.35,fb,fw,fh,"Módulo quântico","#B0281A",xq-(6.0+DX)/2+0.9)
    if marc: f.mar(xc-(6.0+DX)/2-0.35,ftop,"b"); f.mar(xq-(6.0+DX)/2-0.35,ftop,"a")
    yj=fb-1.4; wf=5.2; xf0=cen(wf)
    f.lin((xc,fb),(xc,yj)); f.lin((xq,fb),(xq,yj))
    f.seta((xc,yj),(xf0,yj)); f.seta((xq,yj),(xf0+wf+DX,yj))
    yf=yj-0.7
    if fusao=="soma": f.caixa(xf0,yf,wf,1.4,TQ,"Fusão","h = α·h$_c$ + (1 − α)·h$_q$"); sai=("Linear 32 → 2 e softmax","66 parâmetros")
    else: f.caixa(xf0,yf,wf,1.4,TQ,"Concatenação" if LANG=="pt" else "Concatenation","[h$_c$ ; h$_q$], 64 dimensões"); sai=("Linear 64 → 2 e softmax","130 parâmetros")
    if marc: f.mar(xf0,yf+1.4+DY+0.1,"c")
    f.seta((xf0+wf/2,yf),(xf0+wf/2,yf-0.5)); yo=yf-0.5-1.4-DY; f.caixa(cen(7.2),yo,7.2,1.4,AZ,sai[0],sai[1])
    # color legend
    ly=yo-1.6
    for i,(cor,tx) in enumerate(([(CZ,"Congelado"),(AZ,"Clássico treinável"),(VM,"Circuito quântico"),(LA,"Redução e codificação"),(RX,"Leitura e projeção"),(TQ,"Fusão")] if LANG=="en" else [(CZ,"Congelado"),(AZ,"Clássico treinável"),(LA,"Redução e codificação"),(VM,"Circuito quântico"),(RX,"Leitura e projeção"),(TQ,"Fusão")])):
        f.chave(([0.8,8.2][i%2] if LANG=="en" else -0.5+(i%3)*5.7),ly-((i//2) if LANG=="en" else (i//3))*0.75,cor,tx)
    return f
RED=("Redução e codificação","Linear 192 → 6, π·tanh\n1 158 parâmetros",LA)
def novo(): f=Fig(); y0=topo(f); return f,y0
F={}
# 1 linear
f,y0=novo(); so_classico(f,y0,[("Camada de saída","Linear 192 → 2 e softmax\n386 parâmetros",AZ)]); F["fig_arq_linear"]=f
# 2 mlp
f,y0=novo(); so_classico(f,y0,[("Módulo clássico","Linear 192 → 32 e ReLU\n6 176 parâmetros",AZ),("Camada de saída","Linear 32 → 2 e softmax\n66 parâmetros",AZ)]); F["fig_arq_mlp"]=f
SAI=lambda: None
Q_QCNN=[RED,("Circuito QCNN","6 qubits\n25 parâmetros",VM),("Leitura de ⟨Z₀⟩","Linear 1 → 32 | 64 par.",RX)]
Q_MINI=[RED,("Mini-rede clássica","6 → 3 → 1\n25 parâmetros",AZ),("Projeção","Linear 1 → 32 | 64 par.",CZ)]
Q_REENV=[RED,("Circuito com re-envio","6 qubits, 2 camadas\n48 parâmetros",VM),("Leitura (12 saídas)","Linear 12 → 32 | 416 par.",RX)]
Q_DUPLO=[RED,("Dois circuitos paralelos","codificação RY e RY+RZ\n96 parâmetros",VM),("Leitura (24 saídas)","Linear 24 → 32 | 800 par.",RX)]
Q_FOUR=[RED,("Série de Fourier","cos kx e sen kx, k = 1, 2\n24 atributos",AZ),("Camada linear","24 → 12 | 300 parâmetros",CZ)]
for nome,qb,kw in [("fig_arq_hibrido",Q_QCNN,{}),("fig_arq_minirede",Q_MINI,{}),("fig_arq_reenvio",Q_REENV,{}),("fig_arq_duplo",Q_DUPLO,{}),("fig_arq_fourier",Q_FOUR,{}),("fig_arq_concat",Q_REENV,{"fusao":"concat"}),("fig_arq_sem_classico",Q_REENV,{"cl":("Módulo clássico","desligado (α ≈ 0)",CL)})]:
    f,y0=novo(); hibrido(f,y0,qb,**kw); F[nome]=f
for n,f in F.items():
    if LANG == "en" and n != "fig_arq_hibrido": continue
    f.salvar(n); print(n)
