# Figure 2 with the Qiskit drawer: (a) QCNN by stages (C and P blocks as named instructions, official-tutorial style)
# and (b) the convolution block and pooling expanded gate by gate.
import matplotlib; matplotlib.use("Agg")
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Gate, Parameter, ParameterVector
COR = {"ry": ("#eb6834", "#ffffff"), "cx": ("#2a78d6", "#ffffff"), "cry": ("#6250d6", "#ffffff"),
       "C": ("#2a78d6", "#ffffff"), "P": ("#6250d6", "#ffffff"), "measure": ("#444444", "#ffffff")}
estilo = {"displaycolor": COR, "fontsize": 15, "subfontsize": 14, "linecolor": "#444444", "creglinecolor": "#444444"}

# (a)
x = ParameterVector("x", 6)
q = QuantumRegister(6, "q"); c = ClassicalRegister(1, "c")
qa = QuantumCircuit(q, c)
for i in range(6): qa.ry(x[i], i)
qa.barrier()
for a, b in [(0, 3), (1, 4), (2, 5)]: qa.append(Gate("C", 2, []), [a, b])
for a, b in [(0, 3), (1, 4), (2, 5)]: qa.append(Gate("P", 2, []), [a, b])
qa.barrier()
qa.append(Gate("C", 2, []), [0, 1]); qa.append(Gate("P", 2, []), [0, 1]); qa.barrier()
qa.append(Gate("C", 2, []), [0, 2]); qa.append(Gate("P", 2, []), [0, 2]); qa.barrier()
qa.measure(0, 0)
fa = qa.draw("mpl", style=estilo, fold=-1, scale=0.75)
fa.savefig("overleaf_pt/figuras/fig_circuito_a.pdf", bbox_inches="tight"); fa.savefig("overleaf_pt/figuras/fig_circuito_a.png", dpi=220, bbox_inches="tight")
# (b)
ra, rb = QuantumRegister(1, "a"), QuantumRegister(1, "b")
t = [Parameter(f"θ{k}") for k in range(4)]; ph = Parameter("φ")
qb = QuantumCircuit(ra, rb)
qb.ry(t[0], 0); qb.ry(t[1], 1); qb.cx(0, 1); qb.ry(t[2], 0); qb.ry(t[3], 1); qb.cx(1, 0); qb.barrier(); qb.cry(ph, 1, 0)
fb = qb.draw("mpl", style=estilo, fold=-1, scale=0.75)
fb.savefig("overleaf_pt/figuras/fig_circuito_b.pdf", bbox_inches="tight"); fb.savefig("overleaf_pt/figuras/fig_circuito_b.png", dpi=220, bbox_inches="tight")
from PIL import Image
for n in "ab":
    im = Image.open(f"overleaf_pt/figuras/fig_circuito_{n}.png"); w, h = im.size; k = 4.69 / (w / 220)
    print(n, "width", round(w / 220, 2), "height", round(h / 220, 2), "| after fitting 4.69 in: height", round(h / 220 * k, 2), "effective font", round(15 * k, 1), "pt")
