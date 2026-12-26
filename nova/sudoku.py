def solve_sudoku(board):
    b=[list(row) for row in board]
    if len(b)!=9 or any(len(r)!=9 for r in b): raise ValueError("Sudoku must be 9x9")
    def valid(r,c,n):
        return all(b[r][j]!=n for j in range(9)) and all(b[i][c]!=n for i in range(9)) and all(
            b[i][j]!=n for i in range(r//3*3,r//3*3+3) for j in range(c//3*3,c//3*3+3))
    def backtrack():
        best=None; options=None
        for r in range(9):
            for c in range(9):
                if b[r][c]==0:
                    opts=[n for n in range(1,10) if valid(r,c,n)]
                    if not opts: return False
                    if options is None or len(opts)<len(options): best=(r,c); options=opts
        if best is None: return True
        r,c=best
        for n in options:
            b[r][c]=n
            if backtrack(): return True
            b[r][c]=0
        return False
    # Reject duplicate givens.
    original=[list(row) for row in b]
    for r in range(9):
        for c in range(9):
            n=b[r][c]
            if n:
                b[r][c]=0
                if not valid(r,c,n): raise ValueError("Invalid Sudoku givens")
                b[r][c]=n
    return b if backtrack() else None
