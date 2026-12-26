# Generated from notebooks/NOVA_AI_Full_Project.ipynb
import ast, heapq, math, operator, os, re
from collections import deque
import cv2
import numpy as np
import sympy as sp
from PIL import Image, ImageDraw
from .safe_parse import parse_expr

_ALLOWED_BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
 ast.Div:operator.truediv,ast.Pow:operator.pow,ast.Mod:operator.mod,ast.FloorDiv:operator.floordiv}

_ALLOWED_UN={ast.UAdd:operator.pos,ast.USub:operator.neg}

def safe_calculate(expression):
    tree=ast.parse(str(expression),mode="eval")
    def visit(n):
        if isinstance(n,ast.Expression): return visit(n.body)
        if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)): return n.value
        if isinstance(n,ast.BinOp) and type(n.op) in _ALLOWED_BIN:
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Pow) and abs(b)>100: raise ValueError("Exponent limit is 100.")
            v=_ALLOWED_BIN[type(n.op)](a,b)
            if isinstance(v,complex) or not math.isfinite(float(v)): raise ValueError("Non-finite result.")
            return v
        if isinstance(n,ast.UnaryOp) and type(n.op) in _ALLOWED_UN: return _ALLOWED_UN[type(n.op)](visit(n.operand))
        raise ValueError("Only numeric constants and + - * / // % ** parentheses are allowed.")
    return {"expression":str(expression),"result":visit(tree)}

def solve_linear_equation(text,variable="x"):
    if "=" not in text: raise ValueError("Use an equation such as 2*x+5=17.")
    left,right=text.split("=",1); v=sp.Symbol(variable)
    eq=sp.Eq(parse_expr(left),parse_expr(right))
    return {"given":text,"equation":str(eq),"solution":sp.solve(eq,v)}

def symbolic_math(expression,operation="simplify",variable="x"):
    e=parse_expr(str(expression)); v=sp.Symbol(variable)
    ops={"simplify":sp.simplify,"differentiate":lambda q:sp.diff(q,v),
         "integrate":lambda q:sp.integrate(q,v),"factor":sp.factor,
         "expand":sp.expand,"limit":lambda q:sp.limit(q,v,0)}
    if operation not in ops: raise ValueError("Use simplify/differentiate/integrate/factor/expand/limit.")
    return {"expression":str(e),"operation":operation,"result":str(ops[operation](e))}

def solve_maze(grid):
    """Shortest 4-direction path in a rectangular grid. S=start, G=goal, #/1=wall."""
    R=len(grid); C=len(grid[0]) if R else 0
    if not R or any(len(row)!=C for row in grid): raise ValueError("Maze must be a non-empty rectangle.")
    starts=[(r,c) for r in range(R) for c in range(C) if str(grid[r][c]).upper()=="S"]
    goals=[(r,c) for r in range(R) for c in range(C) if str(grid[r][c]).upper()=="G"]
    if len(starts)!=1 or len(goals)!=1: raise ValueError("Maze needs exactly one S and one G.")
    def wall(v): return v in (1, "1", "#", "█", "X", "x")
    start,goal=starts[0],goals[0]; q=deque([start]); parent={start:None}
    while q:
        u=q.popleft()
        if u==goal: break
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            r,c=u[0]+dr,u[1]+dc; v=(r,c)
            if 0<=r<R and 0<=c<C and not wall(grid[r][c]) and v not in parent:
                parent[v]=u; q.append(v)
    if goal not in parent: return {"solved":False,"path":[],"steps":None,"visual":[list(x) for x in grid],"message":"No path connects S to G."}
    path=[]; u=goal
    while u is not None: path.append(u); u=parent[u]
    path.reverse(); view=[list(row) for row in grid]
    for r,c in path[1:-1]: view[r][c]="*"
    return {"solved":True,"path":path,"steps":len(path)-1,"visual":view,"message":f"Shortest path found in {len(path)-1} moves."}

def parse_maze_text(text):
    """Parse rows containing S, G, #, ., 0/1 or spaces."""
    lines=[ln.rstrip("\n") for ln in str(text).splitlines() if ln.strip()]
    rows=[]
    for ln in lines:
        ln=ln.strip()
        if re.fullmatch(r"[SG#Xx. 01_*]+",ln):
            rows.append(list(ln.replace(" ","#")))
    if not rows: raise ValueError("Paste a maze grid using S=start, G=goal, #=wall and .=open path.")
    width=max(map(len,rows)); rows=[r+['#']*(width-len(r)) for r in rows]
    return rows

def _boundary_opening_centres(mask):
    """Return centres of contiguous free runs along the four image borders."""
    h,w=mask.shape; runs=[]
    for side,arr in [("top",mask[0,:]),("bottom",mask[-1,:]),("left",mask[:,0]),("right",mask[:,-1])]:
        ids=np.flatnonzero(arr>0)
        if len(ids)==0: continue
        chunks=[]
        for idx in ids:
            if not chunks or idx-chunks[-1][-1]>max(2,int(min(h,w)*0.012)): chunks.append([int(idx)])
            else: chunks[-1].append(int(idx))
        for g in chunks:
            if len(g)>=2:
                mid=int(round(sum(g)/len(g)))
                runs.append((mid,0) if side=="top" else (mid,h-1) if side=="bottom" else (0,mid) if side=="left" else (w-1,mid))
    # Deduplicate corner detections.
    unique=[]
    for p in runs:
        if all((p[0]-q[0])**2+(p[1]-q[1])**2>16 for q in unique): unique.append(p)
    return unique

def solve_maze_image(path, start_xy=None, goal_xy=None, max_side=420, wall_dilate=1):
    """Solve a clean image maze. start_xy/goal_xy are optional ORIGINAL image (x,y) pixels."""
    if not path or not os.path.isfile(str(path)): raise FileNotFoundError("Upload a maze image first.")
    bgr=cv2.imread(str(path))
    if bgr is None: raise ValueError("Could not read this image. Use PNG or JPG.")
    oh,ow=bgr.shape[:2]
    scale=min(1.0,float(max_side)/max(oh,ow))
    if scale<1: bgr=cv2.resize(bgr,(int(ow*scale),int(oh*scale)),interpolation=cv2.INTER_AREA)
    h,w=bgr.shape[:2]
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    # For automatic entrance detection, trim large white page margins around the maze.
    if start_xy is None or goal_xy is None:
        dark=(gray < 110).astype(np.uint8)
        ys0,xs0=np.where(dark>0)
        if len(xs0)>20:
            x0=max(0,int(xs0.min())-3); x1=min(w,int(xs0.max())+4)
            y0=max(0,int(ys0.min())-3); y1=min(h,int(ys0.max())+4)
            if (x1-x0)>=20 and (y1-y0)>=20:
                bgr=bgr[y0:y1,x0:x1]; gray=gray[y0:y1,x0:x1]
                h,w=gray.shape
    # Otsu is more robust than a fixed threshold across scanned/photographed pages.
    _,free=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # Keep only near-white pixels as corridor; dark walls become zero.
    free=np.where(free>0,255,0).astype(np.uint8)
    if wall_dilate>0:
        walls=255-free
        walls=cv2.dilate(walls,np.ones((3,3),np.uint8),iterations=int(wall_dilate))
        free=255-walls
    if start_xy is not None and goal_xy is not None:
        sx,sy=[int(round(v*scale)) for v in start_xy]; gx,gy=[int(round(v*scale)) for v in goal_xy]
        start=(sx,sy); goal=(gx,gy)
    else:
        openings=_boundary_opening_centres(free)
        if len(openings)<2:
            raise ValueError("Could not auto-detect two boundary entrances. Use a clean crop with visible openings, or set start_xy and goal_xy in the function call.")
        # Choose the two most separated boundary openings.
        pair=max(((a,b) for i,a in enumerate(openings) for b in openings[i+1:]),key=lambda z:(z[0][0]-z[1][0])**2+(z[0][1]-z[1][1])**2)
        start,goal=pair
        # Close the outer page/background ring except at the two selected entrances.
        # This prevents BFS from taking a shortcut around the outside of the printed maze.
        free[0,:]=0; free[-1,:]=0; free[:,0]=0; free[:,-1]=0
        radius=max(3,int(min(h,w)*0.012))
        for x,y in (start,goal):
            if y==0: free[0,max(0,x-radius):min(w,x+radius+1)]=255
            elif y==h-1: free[-1,max(0,x-radius):min(w,x+radius+1)]=255
            elif x==0: free[max(0,y-radius):min(h,y+radius+1),0]=255
            elif x==w-1: free[max(0,y-radius):min(h,y+radius+1),-1]=255
    def nearest_open(p):
        x,y=p
        if not (0<=x<w and 0<=y<h): raise ValueError("Start/goal coordinate lies outside the image.")
        if free[y,x]>0:return (x,y)
        ys,xs=np.where(free>0)
        if not len(xs):raise ValueError("No walkable pixels found. Ensure walls are dark and corridors are light.")
        k=int(np.argmin((xs-x)**2+(ys-y)**2))
        if (xs[k]-x)**2+(ys[k]-y)**2>max(25,(min(h,w)*0.06)**2):
            raise ValueError("Start/goal is not close to a walkable corridor. Check coordinates or image contrast.")
        return (int(xs[k]),int(ys[k]))
    start=nearest_open(start); goal=nearest_open(goal)
    # BFS on a downscaled binary corridor mask; parent map stores predecessor pixels.
    from collections import deque
    q=deque([start]); parent={start:None}; found=False
    while q:
        x,y=q.popleft()
        if (x,y)==goal: found=True; break
        for nx,ny in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            p=(nx,ny)
            if 0<=nx<w and 0<=ny<h and free[ny,nx]>0 and p not in parent:
                parent[p]=(x,y);q.append(p)
    if not found: raise ValueError("No connected path found. Try wall_dilate=0 or specify entrance coordinates.")
    path=[]; p=goal
    while p is not None: path.append(p);p=parent[p]
    path.reverse()
    # Draw a readable overlay, then scale it back to original dimensions.
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    overlay=Image.fromarray(rgb); draw=ImageDraw.Draw(overlay)
    stride=max(1,len(path)//2500)
    pts=[(x,y) for x,y in path[::stride]]
    if pts[-1]!=path[-1]:pts.append(path[-1])
    if len(pts)>1:draw.line(pts,fill=(0,190,90),width=max(2,int(min(h,w)*0.009)))
    rad=max(4,int(min(h,w)*0.018))
    for x,y,col in [(start[0],start[1],(30,120,255)),(goal[0],goal[1],(255,70,70))]:
        draw.ellipse((x-rad,y-rad,x+rad,y+rad),fill=col,outline=(255,255,255),width=2)
    if scale<1: overlay=overlay.resize((ow,oh),Image.Resampling.LANCZOS)
    return {"solved":True,"steps":len(path)-1,"path_pixels":len(path),"start_xy":start,"goal_xy":goal,"image":overlay,
            "message":f"Solved with BFS. {len(path)-1:,} pixel-steps on the processed image."}

def solve_n_queens(n=4,max_solutions=20):
    n=int(n)
    if n<1 or n>14: raise ValueError("N must be 1..14.")
    out=[]; cols=set(); d1=set(); d2=set(); pos=[]
    def rec(r):
        if len(out)>=max_solutions:return
        if r==n:
            out.append(["".join("Q" if j==pos[i] else "." for j in range(n)) for i in range(n)]); return
        for c in range(n):
            if c not in cols and r-c not in d1 and r+c not in d2:
                cols.add(c);d1.add(r-c);d2.add(r+c);pos.append(c)
                rec(r+1)
                pos.pop();cols.remove(c);d1.remove(r-c);d2.remove(r+c)
    rec(0);return out

def tower_of_hanoi(n,source="A",aux="B",target="C"):
    if not 0<=int(n)<=20: raise ValueError("n must be 0..20.")
    moves=[]
    def rec(k,a,b,c):
        if not k:return
        rec(k-1,a,c,b);moves.append((a,c));rec(k-1,b,a,c)
    rec(int(n),source,aux,target);return moves

def graph_bfs(graph,start):
    seen={start};q=deque([start]);order=[]
    while q:
        u=q.popleft();order.append(u)
        for v in graph.get(u,[]):
            if v not in seen:seen.add(v);q.append(v)
    return order

def graph_dfs(graph,start):
    seen=set();order=[]
    def visit(u):
        seen.add(u);order.append(u)
        for v in graph.get(u,[]):
            if v not in seen:visit(v)
    visit(start);return order

def dijkstra(graph,start,goal):
    dist={start:0};parent={};heap=[(0,start)]
    while heap:
        d,u=heapq.heappop(heap)
        if d!=dist.get(u):continue
        if u==goal:break
        for v,w in graph.get(u,[]):
            if w<0:raise ValueError("Dijkstra requires non-negative weights.")
            nd=d+w
            if nd<dist.get(v,float("inf")):
                dist[v]=nd;parent[v]=u;heapq.heappush(heap,(nd,v))
    if goal not in dist:return {"reachable":False,"distance":None,"path":[]}
    path=[goal]
    while path[-1]!=start:path.append(parent[path[-1]])
    return {"reachable":True,"distance":dist[goal],"path":path[::-1]}

def ohms_law(voltage=None,current=None,resistance=None):
    supplied=sum(v is not None for v in (voltage,current,resistance))
    if supplied!=2:raise ValueError("Provide exactly two of voltage/current/resistance.")
    if voltage is None:voltage=current*resistance
    elif current is None:current=voltage/resistance
    else:resistance=voltage/current
    return {"voltage_V":voltage,"current_A":current,"resistance_ohm":resistance,"power_W":voltage*current}

def series_resistance(values):
    if not values or any(v<0 for v in values):raise ValueError("Use non-negative resistor values.")
    return float(sum(values))

def parallel_resistance(values):
    if not values or any(v<=0 for v in values):raise ValueError("Parallel resistances must be positive.")
    return float(1/sum(1/v for v in values))

def voltage_divider(vin,r1,r2):
    if r1<0 or r2<=0:raise ValueError("Invalid resistance.")
    return vin*r2/(r1+r2)

def current_divider(total,r1,r2):
    if r1<=0 or r2<=0:raise ValueError("Resistances must be positive.")
    return {"I1_A":total*r2/(r1+r2),"I2_A":total*r1/(r1+r2)}

def rc_time_constant(R,C):return R*C

def rl_time_constant(L,R):
    if R<=0:raise ValueError("R must be positive.")
    return L/R

def solve_resistive_nodal(resistors,current_injections=None,fixed_voltages=None,reference="GND"):
    # resistor tuples (node_a,node_b,ohms); injection positive INTO node
    current_injections=current_injections or {}; fixed=dict(fixed_voltages or {});fixed.setdefault(reference,0.0)
    nodes=set(current_injections)
    for a,b,r in resistors:
        if r<=0:raise ValueError("Resistance must be positive.")
        nodes.update((a,b))
    unknown=sorted(nodes-set(fixed))
    if not unknown:return fixed
    ix={n:i for i,n in enumerate(unknown)}
    G=np.zeros((len(unknown),len(unknown))); I=np.array([current_injections.get(n,0.0) for n in unknown],float)
    for a,b,r in resistors:
        g=1/r
        if a in ix:
            G[ix[a],ix[a]]+=g
            if b in ix:G[ix[a],ix[b]]-=g
            else:I[ix[a]]+=g*fixed[b]
        if b in ix:
            G[ix[b],ix[b]]+=g
            if a in ix:G[ix[b],ix[a]]-=g
            else:I[ix[b]]+=g*fixed[a]
    try:v=np.linalg.solve(G,I)
    except np.linalg.LinAlgError as e:raise ValueError("Floating or singular circuit.") from e
    result=dict(fixed);result.update({n:float(v[i]) for n,i in ix.items()});return result

def tool_result(name,result,ok=True): return {"ok":bool(ok),"tool":name,"result":result}

TOOL_REGISTRY={
 "calculator":lambda a:tool_result("calculator",safe_calculate(a["expression"])),
 "equation":lambda a:tool_result("symbolic_math",solve_linear_equation(a["equation"])),
 "differentiate":lambda a:tool_result("symbolic_math",symbolic_math(a["expression"],"differentiate")),
 "integrate":lambda a:tool_result("symbolic_math",symbolic_math(a["expression"],"integrate")),
 "queens":lambda a:tool_result("n_queens",solve_n_queens(a.get("n",4))),
 "hanoi":lambda a:tool_result("tower_of_hanoi",tower_of_hanoi(a.get("n",3))),
 "ohms_law":lambda a:tool_result("ohms_law",ohms_law(**a)),
}

def plan_task(text, has_image=False):
    t=str(text or "").strip(); low=t.lower()
    if has_image and any(k in low for k in ("maze","labyrinth","path","solve")):
        return {"tool":"maze_image","args":{},"reason":"Image maze request routed to OpenCV preprocessing + BFS."}
    m=re.search(r"(?:differentiate|derivative of|differentiate the expression)\s+(.+)",t,re.I)
    if m:return {"tool":"differentiate","args":{"expression":m.group(1).rstrip("? .")},"reason":"Symbolic derivative request."}
    m=re.search(r"(?:integrate|integral of)\s+(.+)",t,re.I)
    if m:return {"tool":"integrate","args":{"expression":m.group(1).rstrip("? .")},"reason":"Symbolic integration request."}
    m=re.search(r"(?:solve\s+)?(\d+)\s*[- ]?queens",low)
    if m:return {"tool":"queens","args":{"n":int(m.group(1))},"reason":"N-Queens puzzle request."}
    m=re.search(r"(?:tower of hanoi|hanoi)\s*(?:with)?\s*(\d+)",low)
    if m:return {"tool":"hanoi","args":{"n":int(m.group(1))},"reason":"Tower of Hanoi request."}
    if "maze" in low and re.search(r"[SG]",t) and ("#" in t or "." in t):
        return {"tool":"maze_text","args":{"grid_text":t},"reason":"Text maze routed to BFS shortest-path solver."}
    m=re.search(r"([\w\s+*/().^=-]+=[\w\s+*/().^-]+)",t)
    if m and re.search(r"solve|equation",low):
        eq=re.sub(r"^(?:please\s+)?(?:solve|equation)\s+","",m.group(1),flags=re.I).strip()
        return {"tool":"equation","args":{"equation":eq},"reason":"Equation-solving request."}
    if re.fullmatch(r"[0-9\s().+*/%^-]+",t):return {"tool":"calculator","args":{"expression":t.replace("^","**")},"reason":"Arithmetic expression."}
    if "ohm" in low and "law" in low:
        nums=re.findall(r"-?\d+(?:\.\d+)?",t)
        if len(nums)>=2:return {"tool":"ohms_law","args":{"voltage":float(nums[0]),"resistance":float(nums[1])},"reason":"Ohm's law request."}
    return {"tool":"llm","args":{"prompt":t},"reason":"General language request."}
