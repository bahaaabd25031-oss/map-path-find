"""Graph map pathfinder: BFS, DFS, Dijkstra, Bellman-Ford, A*, D* Lite.
Run:  streamlit run graph_map.py      (pip install streamlit; optional: pip install osmnx)
"""
import heapq
import json
import math
import os
import random
import statistics
import tempfile
import time
import tracemalloc
from collections import deque

INF = math.inf


# ---------------------------------------------------------------- Graph
class Graph:
    """Undirected weighted graph stored as an adjacency dict."""

    def __init__(self):
        self.pos = {}   # node id -> (x, y)
        self.adj = {}   # node id -> {neighbor: weight}
        self._next = 0

    def add_node(self, x, y):
        n = self._next
        self._next += 1
        self.pos[n] = (x, y)
        self.adj[n] = {}
        return n

    def dist(self, a, b):
        (x1, y1), (x2, y2) = self.pos[a], self.pos[b]
        return math.hypot(x1 - x2, y1 - y2) / 10.0   # weight unit = 10 px

    def add_edge(self, a, b):
        if a != b:
            w = self.dist(a, b)
            self.adj[a][b] = w
            self.adj[b][a] = w

    def remove_edge(self, a, b):
        self.adj[a].pop(b, None)
        self.adj[b].pop(a, None)

    def remove_node(self, n):
        for m in list(self.adj[n]):
            self.adj[m].pop(n, None)
        del self.adj[n], self.pos[n]

    def edges(self):
        return [(a, b, w) for a in self.adj for b, w in self.adj[a].items() if a < b]


# ----------------------------------------------------------- Algorithms
# Each returns (visited_order, path). path == [] means no path.
def _rebuild(par, s, t):
    if s != t and t not in par:
        return []
    p = [t]
    while p[-1] != s:
        p.append(par[p[-1]])
    return p[::-1]


def bfs(g, s, t):
    par, seen, order, q = {}, {s}, [], deque([s])
    while q:
        u = q.popleft()
        order.append(u)
        if u == t:
            break
        for v in g.adj[u]:
            if v not in seen:
                seen.add(v)
                par[v] = u
                q.append(v)
    return order, (_rebuild(par, s, t) if t in seen else [])


def dfs(g, s, t):
    par, seen, order, st, found = {}, set(), [], [(s, None)], False
    while st:
        u, p = st.pop()
        if u in seen:
            continue
        seen.add(u)
        if p is not None:
            par[u] = p
        order.append(u)
        if u == t:
            found = True
            break
        for v in g.adj[u]:
            if v not in seen:
                st.append((v, u))
    return order, (_rebuild(par, s, t) if found else [])


def dijkstra(g, s, t):
    d, par, done, order, h = {s: 0.0}, {}, set(), [], [(0.0, s)]
    while h:
        du, u = heapq.heappop(h)
        if u in done:
            continue
        done.add(u)
        order.append(u)
        if u == t:
            break
        for v, w in g.adj[u].items():
            nd = du + w
            if nd < d.get(v, INF):
                d[v] = nd
                par[v] = u
                heapq.heappush(h, (nd, v))
    return order, (_rebuild(par, s, t) if t in done else [])


def bellman_ford(g, s, t):
    d, par, order = {n: INF for n in g.adj}, {}, [s]
    d[s] = 0.0
    E = [(a, b, w) for a in g.adj for b, w in g.adj[a].items()]
    for _ in range(len(g.adj) - 1):
        changed = False
        for u, v, w in E:
            if d[u] + w < d[v]:
                if d[v] == INF:
                    order.append(v)
                d[v] = d[u] + w
                par[v] = u
                changed = True
        if not changed:
            break
    return order, (_rebuild(par, s, t) if d[t] < INF else [])


def astar(g, s, t):
    gs, par, closed, order = {s: 0.0}, {}, set(), []
    h = [(g.dist(s, t), s)]
    while h:
        _, u = heapq.heappop(h)
        if u in closed:
            continue
        closed.add(u)
        order.append(u)
        if u == t:
            break
        for v, w in g.adj[u].items():
            ng = gs[u] + w
            if ng < gs.get(v, INF):
                gs[v] = ng
                par[v] = u
                heapq.heappush(h, (ng + g.dist(v, t), v))
    return order, (_rebuild(par, s, t) if t in closed else [])


def dstar_lite(g, s, t):
    """D* Lite initial plan (search backward from goal, as in Koenig & Likhachev)."""
    gv = {n: INF for n in g.adj}
    rhs = {n: INF for n in g.adj}
    ver = {n: 0 for n in g.adj}
    inq = set()
    U, order = [], []

    def key(u):
        m = min(gv[u], rhs[u])
        return (m + g.dist(s, u), m)

    def insert(u):
        ver[u] += 1
        inq.add(u)
        k = key(u)
        heapq.heappush(U, (k[0], k[1], u, ver[u]))

    def update(u):
        if u != t:
            rhs[u] = min((w + gv[v] for v, w in g.adj[u].items()), default=INF)
        if u in inq:
            inq.discard(u)
            ver[u] += 1
        if gv[u] != rhs[u]:
            insert(u)

    def top():
        while U and (U[0][3] != ver[U[0][2]] or U[0][2] not in inq):
            heapq.heappop(U)
        return U[0] if U else None

    rhs[t] = 0.0
    insert(t)
    while True:
        T = top()
        if T is None:
            break
        if not ((T[0], T[1]) < key(s) or rhs[s] != gv[s]):
            break
        heapq.heappop(U)
        u = T[2]
        inq.discard(u)
        if (T[0], T[1]) < key(u):
            insert(u)
        elif gv[u] > rhs[u]:
            gv[u] = rhs[u]
            order.append(u)
            for v in g.adj[u]:
                update(v)
        else:
            gv[u] = INF
            update(u)
            for v in g.adj[u]:
                update(v)
    if gv[s] == INF:
        return order, []
    path, c = [s], s
    while c != t and len(path) <= len(g.adj):
        c = min(g.adj[c], key=lambda v: g.adj[c][v] + gv[v], default=None)
        if c is None:
            return order, []
        path.append(c)
    return order, (path if path[-1] == t else [])


ALGOS = {
    "BFS": bfs, "DFS": dfs, "Dijkstra": dijkstra, "Bellman-Ford": bellman_ford,
    "A*": astar, "D* Lite / LPA*": dstar_lite,
}


def run_timed(fn, g, s, t):
    """Times ONLY the algorithm call (nanosecond resolution)."""
    t0 = time.perf_counter_ns()
    order, path = fn(g, s, t)
    ns = time.perf_counter_ns() - t0
    return order, path, ns


def fmt_time(ns):
    return f"{ns / 1e6:.4f} ms  ({ns / 1e3:.1f} \u00b5s)"


def path_cost(g, path):
    return sum(g.adj[a][b] for a, b in zip(path, path[1:]))


def random_graph(n=16, w=900, h=560):
    g = Graph()
    pts = []
    while len(pts) < n:
        p = (random.randint(40, w - 40), random.randint(40, h - 40))
        if all(math.dist(p, q) > 80 for q in pts):
            pts.append(p)
    ids = [g.add_node(*p) for p in pts]
    for a in ids:
        for b in sorted(ids, key=lambda m: g.dist(a, m))[1:3]:
            g.add_edge(a, b)
    while True:   # connect components
        comp, seen = [], set()
        for a in ids:
            if a in seen:
                continue
            c, q = {a}, [a]
            while q:
                for v in g.adj[q.pop()]:
                    if v not in c:
                        c.add(v)
                        q.append(v)
            seen |= c
            comp.append(c)
        if len(comp) == 1:
            return g
        a, b = min(((x, y) for x in comp[0] for y in ids if y not in comp[0]),
                   key=lambda p: g.dist(*p))
        g.add_edge(a, b)


# ------------------------------------------------------------------ CPU usage
def measure_cpu(fn, g, s, t, min_wall=0.25):
    """Repeats the algorithm for ~min_wall seconds and returns
    (cpu_ns_per_run, cpu_percent). Repetition is needed because OS CPU-time
    counters are far too coarse to measure a single microsecond-scale run.
    cpu_percent is the share of TOTAL machine CPU capacity (all cores), like
    Task Manager; one fully busy core on N cores = 100/N %."""
    import os
    reps, w0, c0 = 0, time.perf_counter(), time.process_time()
    while True:
        fn(g, s, t)
        reps += 1
        wall = time.perf_counter() - w0
        if wall >= min_wall:
            break
    cpu = time.process_time() - c0
    return cpu / reps * 1e9, cpu / wall * 100.0 / (os.cpu_count() or 1)


# ------------------------------------------------------------------ Extensions
MODES = {"move": "Move / drag nodes", "node": "Add node (click empty space)",
         "edge": "Add / remove edge (click 2 nodes)", "delete": "Delete node",
         "start": "Set start", "goal": "Set goal"}


def set_edge(g, a, b, directed, w=None):
    """Toggle an edge. directed=True touches only a->b. w=None means auto (distance)."""
    if a == b or a not in g.adj or b not in g.adj:
        return
    if directed:
        if b in g.adj[a]:
            del g.adj[a][b]
        else:
            g.adj[a][b] = g.dist(a, b) if w is None else float(w)
    elif b in g.adj[a] or a in g.adj[b]:
        g.remove_edge(a, b)
    else:
        ww = g.dist(a, b) if w is None else float(w)
        g.adj[a][b] = g.adj[b][a] = ww


def move_node(g, n, x, y):
    """Moves a node; edges whose weight was the automatic distance follow it."""
    old = {m: g.dist(n, m) for m in g.adj if m != n and (m in g.adj[n] or n in g.adj[m])}
    g.pos[n] = (x, y)
    for m, od in old.items():
        nd = g.dist(n, m)
        if n in g.adj[m] and abs(g.adj[m][n] - od) < 1e-9:
            g.adj[m][n] = nd
        if m in g.adj[n] and abs(g.adj[n][m] - od) < 1e-9:
            g.adj[n][m] = nd


def drawable_edges(g):
    """(a, b, w, bidirectional). Two-way edges with equal weight appear once."""
    out = []
    for a in g.adj:
        for b, w in g.adj[a].items():
            if a in g.adj[b] and abs(g.adj[b][a] - w) < 1e-9:
                if a < b:
                    out.append((a, b, w, True))
            else:
                out.append((a, b, w, False))
    return out


def node_radius(n):
    return 16 if n <= 60 else max(3.0, 16 * (60 / n) ** 0.5)


def negative_cycle(g, s):
    """True if a negative cycle is reachable from s (Bellman-Ford check)."""
    d = {n: INF for n in g.adj}
    d[s] = 0.0
    E = [(a, b, w) for a in g.adj for b, w in g.adj[a].items()]
    for _ in range(len(g.adj)):
        changed = False
        for u, v, w in E:
            if d[u] + w < d[v]:
                d[v] = d[u] + w
                changed = True
        if not changed:
            return False
    return True


def is_symmetric(g):
    return all(a in g.adj[b] and abs(g.adj[b][a] - w) < 1e-9
               for a in g.adj for b, w in g.adj[a].items())


def check_algorithm(g, s, name):
    """Returns a reason string if the algorithm cannot be used on this graph."""
    neg = any(w < 0 for nb in g.adj.values() for w in nb.values())
    if name in ("Dijkstra", "A*", "D* Lite / LPA*") and neg:
        return "needs non-negative weights (use Bellman-Ford)"
    if name == "D* Lite / LPA*" and not is_symmetric(g):
        return "needs an undirected graph (equal weights both ways)"
    if name == "Bellman-Ford" and neg and negative_cycle(g, s):
        return "negative cycle reachable from start, so shortest path is undefined"
    return None


def astar_note(g):
    if any(w < g.dist(a, b) - 1e-9 for a in g.adj for b, w in g.adj[a].items()):
        return ("Some edge weights are below the straight-line distance, so the A* "
                "heuristic is not admissible and its path may not be optimal.")
    return None


def measure_memory(fn, g, s, t):
    """Peak Python memory (KB) allocated during one run. Measured in a separate
    run, because tracemalloc slows execution and would distort the timer."""
    tracemalloc.start()
    try:
        fn(g, s, t)
        return tracemalloc.get_traced_memory()[1] / 1024.0
    finally:
        tracemalloc.stop()


def compare_all(g, s, t, reps):
    rows = []
    for name, fn in ALGOS.items():
        err = check_algorithm(g, s, name)
        if err:
            rows.append({"Algorithm": name, "Note": "skipped: " + err})
            continue
        times, order, path = [], [], []
        for i in range(reps):
            order, path, ns = run_timed(fn, g, s, t)
            times.append(ns)
        cpu_ns, cpu_pct = measure_cpu(fn, g, s, t)
        note = {"BFS": "ignores weights", "DFS": "ignores weights"}.get(name, "")
        if name == "A*" and astar_note(g):
            note = "heuristic not admissible"
        rows.append({
            "Algorithm": name,
            "Median time (\u00b5s)": f"{statistics.median(times) / 1e3:.2f}",
            "Min time (\u00b5s)": f"{min(times) / 1e3:.2f}",
            "Nodes visited": str(len(order)),
            "Path nodes": str(len(path)) if path else "none",
            "Path cost": f"{path_cost(g, path):.2f}" if path else "-",
            "CPU time (\u00b5s)": f"{cpu_ns / 1e3:.2f}",
            "CPU usage (all cores)": f"{cpu_pct:.1f} %",
            "Peak memory (KB)": f"{measure_memory(fn, g, s, t):.1f}",
            "Note": note})
    return rows


def graph_sig(g, s, t):
    return hash((repr(sorted(g.pos.items())),
                 repr(sorted((a, sorted(nb.items())) for a, nb in g.adj.items())), s, t))


def graph_to_dict(g, s, t):
    return {"version": 1, "nodes": [[n, x, y] for n, (x, y) in g.pos.items()],
            "edges": [[a, b, w] for a in g.adj for b, w in g.adj[a].items()],
            "start": s, "goal": t, "next_id": g._next}


def graph_from_dict(d):
    g = Graph()
    for n, x, y in d["nodes"]:
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("bad node position")
        g.pos[int(n)] = (x, y)
        g.adj[int(n)] = {}
    for a, b, w in d["edges"]:
        a, b, w = int(a), int(b), float(w)
        if a not in g.adj or b not in g.adj or a == b or not math.isfinite(w):
            raise ValueError("bad edge")
        g.adj[a][b] = w
    g._next = max(int(d.get("next_id", 0)), max(g.pos, default=-1) + 1)
    s, t = d.get("start"), d.get("goal")
    return g, (s if s in g.pos else None), (t if t in g.pos else None)


def graph_from_geo(nodes, edges, directed=False, width=900, height=560, margin=40):
    """nodes {id: (lat, lon)}, edges [(u, v, length_m)] -> (Graph, metres per weight unit).
    Local flat projection; weight = road length in the same unit as the straight-line
    heuristic (1 unit = 10 px), never below the straight-line distance, so A* stays admissible."""
    ids = list(nodes)
    lat0 = sum(nodes[i][0] for i in ids) / len(ids)
    lon0 = sum(nodes[i][1] for i in ids) / len(ids)
    kx = math.cos(math.radians(lat0)) * 111320.0
    xy = {i: ((nodes[i][1] - lon0) * kx, (lat0 - nodes[i][0]) * 110540.0) for i in ids}
    x0, y0 = min(p[0] for p in xy.values()), min(p[1] for p in xy.values())
    wm = max(max(p[0] for p in xy.values()) - x0, 1.0)
    hm = max(max(p[1] for p in xy.values()) - y0, 1.0)
    scale = min((width - 2 * margin) / wm, (height - 2 * margin) / hm)
    g, new = Graph(), {}
    for i in ids:
        new[i] = g.add_node(round(margin + (xy[i][0] - x0) * scale, 1),
                            round(margin + (xy[i][1] - y0) * scale, 1))
    for u, v, length in edges:
        if u == v or u not in new or v not in new:
            continue
        a, b = new[u], new[v]
        w = max(length * scale / 10.0, g.dist(a, b))
        for x, y in (((a, b),) if directed else ((a, b), (b, a))):
            if w < g.adj[x].get(y, INF):
                g.adj[x][y] = w
    return g, 10.0 / scale


def load_osm(place, dist, directed):
    import osmnx as ox   # optional dependency: pip install osmnx
    G = ox.graph_from_address(place, dist=dist, network_type="drive")
    nodes = {n: (d["y"], d["x"]) for n, d in G.nodes(data=True)}
    edges = [(u, v, d.get("length", 0.0)) for u, v, d in G.edges(data=True)]
    return graph_from_geo(nodes, edges, directed)


_CANVAS_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:sans-serif}
svg{display:block;width:100%;background:#f6f7f9;border-radius:8px;touch-action:none;user-select:none}
text{pointer-events:none}</style></head><body><svg id="s" viewBox="0 0 900 560"></svg><script>
const NS="http://www.w3.org/2000/svg",svg=document.getElementById("s");
let A=null,pos={},sel=null,drag=null,moved=false;
const send=(t,d)=>window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:t},d),"*");
const emit=v=>{v.seq=Date.now()+"-"+Math.random();send("streamlit:setComponentValue",{value:v,dataType:"json"})};
function pt(e){const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;const q=p.matrixTransform(svg.getScreenCTM().inverse());
return[Math.max(0,Math.min(900,q.x)),Math.max(0,Math.min(560,q.y))]}
function el(n,a,txt){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);
if(txt!==undefined)e.textContent=txt;svg.appendChild(e);return e}
function draw(){
svg.textContent="";const r=A.r,V=new Set(A.visited),P=new Set();
A.pedges.forEach(e=>{P.add(e[0]+","+e[1]);P.add(e[1]+","+e[0])});
svg.insertAdjacentHTML("beforeend","<defs>"+["#8b95a5","#f59e0b"].map((c,i)=>'<marker id="m'+i+'" viewBox="0 0 10 10" refX="10" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="'+c+'"/></marker>').join("")+"</defs>");
for(const [a,b,w,bi] of A.edges){
let [x1,y1]=pos[a],[x2,y2]=pos[b];const dx=x2-x1,dy=y2-y1,L=Math.hypot(dx,dy)||1,ux=dx/L,uy=dy/L;
const ox=bi?0:-uy*4,oy=bi?0:ux*4;x1+=ox;y1+=oy;x2+=ox;y2+=oy;
const on=P.has(a+","+b);if(!bi){x2-=ux*r;y2-=uy*r}
el("line",Object.assign({x1:x1,y1:y1,x2:x2,y2:y2,stroke:on?"#f59e0b":"#8b95a5","stroke-width":on?5:2},
bi?{}:{"marker-end":"url(#m"+(on?1:0)+")"}));
if(A.wlabels)el("text",{x:(x1+x2)/2,y:(y1+y2)/2-6,"font-size":11,fill:"#444","text-anchor":"middle"},w.toFixed(1));}
for(const n of A.nodes){const id=n[0],x=pos[id][0],y=pos[id][1];
const col=id===A.s?"#16a34a":id===A.t?"#dc2626":V.has(id)?"#9ec5fe":"#fff";
const c=el("circle",{cx:x,cy:y,r:r,fill:col,stroke:id===sel?"#2563eb":"#222","stroke-width":id===sel?3:1,style:"cursor:pointer"});
c.dataset.id=id;
if(A.labels)el("text",{x:x,y:y+4,"font-size":12,"font-weight":"bold","text-anchor":"middle"},String(id));}}
svg.addEventListener("pointerdown",e=>{if(!A)return;const q=pt(e),t=e.target.dataset?e.target.dataset.id:undefined;
const id=(t!==undefined&&t!=="")?Number(t):null;
if(A.mode==="node"){if(id===null)emit({type:"add_node",x:q[0],y:q[1]});return}
if(id===null)return;
if(A.mode==="move"){drag={id:id,sx:q[0],sy:q[1]};moved=false;svg.setPointerCapture(e.pointerId)}
else if(A.mode==="edge"){if(sel===null){sel=id;draw()}else{const a=sel;sel=null;draw();if(a!==id)emit({type:"edge",a:a,b:id})}}
else if(A.mode==="delete")emit({type:"delete",id:id});
else if(A.mode==="start")emit({type:"start",id:id});
else if(A.mode==="goal")emit({type:"goal",id:id});});
svg.addEventListener("pointermove",e=>{if(!drag)return;const q=pt(e);
if(Math.hypot(q[0]-drag.sx,q[1]-drag.sy)>3)moved=true;if(moved){pos[drag.id]=q;draw()}});
function up(){if(drag&&moved)emit({type:"move",id:drag.id,x:Math.round(pos[drag.id][0]),y:Math.round(pos[drag.id][1])});drag=null}
svg.addEventListener("pointerup",up);svg.addEventListener("pointercancel",up);
window.addEventListener("message",e=>{if(!e.data||e.data.type!=="streamlit:render")return;
const a=e.data.args;if(A&&A.mode!==a.mode)sel=null;A=a;pos={};A.nodes.forEach(n=>{pos[n[0]]=[n[1],n[2]]});
draw();send("streamlit:setFrameHeight",{height:Math.round(document.body.clientWidth*560/900)+4});});
send("streamlit:componentReady",{apiVersion:1});
</script></body></html>"""


def get_canvas():
    """Interactive SVG canvas as a tiny custom Streamlit component (no npm needed)."""
    import streamlit as st
    import streamlit.components.v1 as components

    @st.cache_resource
    def _make():
        d = os.path.join(tempfile.gettempdir(), "graph_map_canvas")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "index.html"), "w", encoding="utf-8") as f:
            f.write(_CANVAS_HTML)
        return components.declare_component("graph_canvas", path=d)
    return _make()


def apply_event(ss, ev, directed, w):
    g = ss.g
    try:
        typ = ev.get("type")
        if typ == "add_node":
            k = g.add_node(int(max(0, min(900, ev["x"]))), int(max(0, min(560, ev["y"]))))
            if ss.s is None: ss.s = k
            elif ss.t is None: ss.t = k
        elif typ == "move" and int(ev["id"]) in g.pos:
            move_node(g, int(ev["id"]), int(max(0, min(900, ev["x"]))), int(max(0, min(560, ev["y"]))))
        elif typ == "delete" and int(ev["id"]) in g.pos:
            n = int(ev["id"])
            g.remove_node(n)
            for k in ("s", "t"):
                if ss[k] == n: ss[k] = None
        elif typ == "start" and int(ev["id"]) in g.pos and int(ev["id"]) != ss.t:
            ss.s = int(ev["id"])
        elif typ == "goal" and int(ev["id"]) in g.pos and int(ev["id"]) != ss.s:
            ss.t = int(ev["id"])
        elif typ == "edge":
            set_edge(g, int(ev["a"]), int(ev["b"]), directed, w)
    except (KeyError, TypeError, ValueError):
        pass


# ------------------------------------------------------------------ GUI (Streamlit)
def make_svg(g, s, t, visited, pedges):
    r = node_radius(len(g.pos))
    E = drawable_edges(g)
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 900 560" '
         'style="background:#f6f7f9;border-radius:8px;font-family:sans-serif"><defs>']
    for i, c in enumerate(("#8b95a5", "#f59e0b")):
        p.append(f'<marker id="m{i}" viewBox="0 0 10 10" refX="10" refY="5" markerUnits="userSpaceOnUse" '
                 f'markerWidth="12" markerHeight="12" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    p.append("</defs>")
    for a, b, w, bi in E:
        on = frozenset((a, b)) in pedges
        (x1, y1), (x2, y2) = g.pos[a], g.pos[b]
        L = math.hypot(x2 - x1, y2 - y1) or 1.0
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        ox, oy = (0, 0) if bi else (-uy * 4, ux * 4)
        x1, y1, x2, y2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy
        if not bi:
            x2, y2 = x2 - ux * r, y2 - uy * r
        mk = "" if bi else f' marker-end="url(#m{int(on)})"'
        p.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{"#f59e0b" if on else "#8b95a5"}" '
                 f'stroke-width="{5 if on else 2}"{mk}/>')
        if len(E) <= 150:
            p.append(f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 6}" font-size="11" fill="#444" '
                     f'text-anchor="middle">{w:.1f}</text>')
    for n, (x, y) in g.pos.items():
        col = "#16a34a" if n == s else "#dc2626" if n == t else "#9ec5fe" if n in visited else "#ffffff"
        p.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}" stroke="#222" stroke-width="1"/>')
        if r >= 8:
            p.append(f'<text x="{x}" y="{y + 4}" font-size="12" font-weight="bold" text-anchor="middle">{n}</text>')
    p.append("</svg>")
    return "".join(p)


def main():
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="Graph Map Pathfinder", layout="wide")
    st.markdown("<style>[data-testid='stMetricValue']{font-size:1rem}"
                "[data-testid='stMetricLabel']{font-size:.75rem}"
                "[data-testid='stCaptionContainer']{font-size:.75rem}</style>",
                unsafe_allow_html=True)
    ss = st.session_state
    if "g" not in ss:
        ss.g = random_graph()
        ss.s, ss.t, ss.res = min(ss.g.pos), max(ss.g.pos), None
    g = ss.g

    def changed():
        ss.res = None
        st.rerun()

    nodes = sorted(g.pos)
    sb = st.sidebar
    sb.header("Algorithm")
    alg = sb.selectbox("Algorithm", list(ALGOS), index=2, label_visibility="collapsed")
    run = sb.button("Run", type="primary", use_container_width=True)
    cmp_run = sb.button("Compare all algorithms", use_container_width=True)
    reps = sb.slider("Compare repetitions", 3, 51, 15, 2)

    sb.header("Edit graph")
    with sb.expander("Add node"):
        x = st.number_input("x", 0, 900, 450)
        y = st.number_input("y", 0, 560, 280)
        if st.button("Add node"):
            k = g.add_node(int(x), int(y))
            if ss.s is None: ss.s = k
            elif ss.t is None: ss.t = k
            changed()
    with sb.expander("Add / remove edge"):
        a = st.selectbox("From", nodes, key="ea")
        b = st.selectbox("To", nodes, key="eb")
        if st.button("Toggle edge") and a is not None and b is not None and a != b:
            g.remove_edge(a, b) if b in g.adj[a] else g.add_edge(a, b)
            changed()
    with sb.expander("Start / goal"):
        ns = st.selectbox("Start", nodes, index=nodes.index(ss.s) if ss.s in nodes else 0, key="ns")
        nt = st.selectbox("Goal", nodes, index=nodes.index(ss.t) if ss.t in nodes else 0, key="nt")
        if st.button("Apply") and ns is not None and nt is not None and ns != nt:
            ss.s, ss.t = ns, nt
            changed()
    with sb.expander("Delete node"):
        d = st.selectbox("Node", nodes, key="dn")
        if st.button("Delete") and d is not None:
            g.remove_node(d)
            for k in ("s", "t"):
                if ss[k] == d: ss[k] = None
            changed()
    with sb.expander("New graph"):
        n = st.slider("Random nodes", 3, 40, 16)
        if st.button("Random graph"):
            ss.g = random_graph(n)
            ss.s, ss.t = min(ss.g.pos), max(ss.g.pos)
            changed()
        if st.button("Empty graph"):
            ss.g, ss.s, ss.t = Graph(), None, None
            changed()

    sb.header("Canvas & edges")
    interactive = sb.checkbox("Interactive canvas", value=True)
    mode = sb.selectbox("Canvas mode", list(MODES), format_func=lambda k: MODES[k])
    with sb.expander("Directed / weighted edges"):
        directed = st.checkbox("Directed edge (one way)")
        custom = st.checkbox("Custom weight (can be negative)")
        wval = st.number_input("Weight", value=1.0, step=0.5)
        a2 = st.selectbox("From", nodes, key="da")
        b2 = st.selectbox("To", nodes, key="db")
        if st.button("Apply edge") and a2 is not None and b2 is not None and a2 != b2:
            set_edge(g, a2, b2, directed, wval if custom else None)
            changed()
        st.caption("Canvas edge mode uses these options too. Clicking an existing edge removes it.")
    with sb.expander("Save / load graph"):
        st.download_button("Download graph (JSON)", json.dumps(graph_to_dict(g, ss.s, ss.t)),
                           "graph.json", "application/json")
        up = st.file_uploader("Load graph (JSON)", type="json")
        if up is not None:
            uid = getattr(up, "file_id", None) or (up.name, up.size)
            if ss.get("loaded") != uid:
                ss.loaded = uid
                try:
                    ng, s2, t2 = graph_from_dict(json.loads(up.getvalue().decode("utf-8")))
                except Exception as e:
                    ss.load_err = f"Could not load graph: {e}"
                else:
                    ss.load_err = None
                    ss.g, ss.s, ss.t = ng, s2, t2
                    changed()
        if ss.get("load_err"):
            st.error(ss.load_err)
    with sb.expander("Real map (OpenStreetMap)"):
        place = st.text_input("Address / place", "Piedmont, California, USA")
        dist = st.slider("Radius (m)", 300, 1500, 600, 100)
        oneway = st.checkbox("Respect one-way streets (D* Lite then unavailable)")
        if st.button("Load map"):
            try:
                with st.spinner("Downloading street network..."):
                    ng, unit = load_osm(place, dist, oneway)
            except ImportError:
                st.error("Install osmnx first:  pip install osmnx")
            except Exception as e:
                st.error(f"Could not load map: {e}")
            else:
                ss.g = ng
                ss.s = min(ng.pos, key=lambda q: sum(ng.pos[q]))
                ss.t = max(ng.pos, key=lambda q: sum(ng.pos[q]))
                ss.unit = (unit, hash(repr(sorted(ng.pos.items()))))
                changed()

    if run:
        if ss.s not in g.adj or ss.t not in g.adj:
            st.warning("Set a start and a goal node first.")
        elif (err := check_algorithm(g, ss.s, alg)):
            ss.res = None
            st.error(f"{alg} cannot run on this graph: {err}.")
        else:
            order, path, ns_ = run_timed(ALGOS[alg], g, ss.s, ss.t)
            cpu_ns, cpu_pct = measure_cpu(ALGOS[alg], g, ss.s, ss.t)
            ss.rid = ss.get("rid", 0) + 1
            ss.res = dict(id=ss.rid, alg=alg, order=order, path=path, ns=ns_, cpu_ns=cpu_ns, cpu_pct=cpu_pct,
                          mem_kb=measure_memory(ALGOS[alg], g, ss.s, ss.t),
                          note=astar_note(g) if alg == "A*" else None)
    if cmp_run:
        if ss.s not in g.adj or ss.t not in g.adj:
            st.warning("Set a start and a goal node first.")
        else:
            with st.spinner("Comparing all algorithms..."):
                ss.cmp = dict(sig=graph_sig(g, ss.s, ss.t), reps=reps, rows=compare_all(g, ss.s, ss.t, reps))

    r = ss.res
    st.title("Graph Map Pathfinder")
    c = st.columns(6)
    c[0].metric("Run time", fmt_time(r["ns"]) if r else "-")
    c[1].metric("CPU time", fmt_time(r["cpu_ns"]) if r else "-")
    c[2].metric("CPU usage (all cores)", f"{r['cpu_pct']:.1f} %" if r else "-")
    c[3].metric("Nodes visited", len(r["order"]) if r else "-")
    c[4].metric("Path nodes", (len(r["path"]) or "No path") if r else "-")
    c[5].metric("Path cost", f"{path_cost(g, r['path']):.2f}" if r and r["path"] else "-")
    st.columns(6)[0].metric("Peak memory", f"{r['mem_kb']:.1f} KB" if r else "-")
    if r and r.get("note"):
        st.warning(r["note"])
    order = r["order"] if r else []
    path = r["path"] if r else []
    k = len(order)
    if len(order) > 1:
        k = st.slider("Step through the search", 0, len(order), len(order), key=f"step{r['id']}")
        if 0 < k < len(order):
            st.caption(f"Step {k}/{len(order)}: visited node {order[k - 1]}")
    shown = set(order[:k])
    pe = [list(e) for e in zip(path, path[1:])] if r and k == len(order) else []
    if interactive:
        E = drawable_edges(g)
        ev = get_canvas()(nodes=[[n, *g.pos[n]] for n in nodes], edges=[list(e) for e in E],
                          s=ss.s, t=ss.t, visited=sorted(shown), pedges=pe, mode=mode,
                          r=node_radius(len(nodes)), labels=node_radius(len(nodes)) >= 8,
                          wlabels=len(E) <= 150, key="canvas", default=None)
        if ev and ev.get("seq") != ss.get("last_seq"):
            ss.last_seq = ev["seq"]
            apply_event(ss, ev, directed, wval if custom else None)
            changed()
    else:
        components.html(make_svg(g, ss.s, ss.t, shown, {frozenset(e) for e in pe}), height=600)
    u = ss.get("unit")
    if u and u[1] == hash(repr(sorted(g.pos.items()))):
        st.caption(f"Real map: 1 weight unit \u2248 {u[0]:.1f} m (weights are road lengths).")
    if r:
        st.caption(f"{r['alg']} visit order: " + " \u2192 ".join(map(str, r["order"])))
        st.caption("Path: " + (" \u2192 ".join(map(str, path)) if path else "none"))
    cm = ss.get("cmp")
    if cm and cm["sig"] == graph_sig(g, ss.s, ss.t):
        st.subheader(f"Comparison (median of {cm['reps']} runs)")
        st.dataframe(cm["rows"])


if __name__ == "__main__":
    main()
