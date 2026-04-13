"""
Universal Maze Solver  v3  —  Works on ANY maze image
======================================================
FIXES vs previous version:
  ✅ Auto-resizes large images (prevents memory crash)
  ✅ Memory-efficient animation (no O(n²) frame rebuilding)
  ✅ Handles transparent backgrounds (PNG with alpha)
  ✅ Scans all 4 edges for entrance/exit
  ✅ Wider gap-scan window (handles thick-walled mazes)

HOW TO USE:
-----------
  Option A — Edit this file:
      Change IMAGE_PATH = "your_maze.jpg"   ← only this line
      Then run:  python maze_solver_universal.py

  Option B — Command line (no editing needed):
      python maze_solver_universal.py maze_7.png
      python maze_solver_universal.py any_maze.jpg

REQUIREMENTS:
    pip install pillow numpy
"""

import sys
import numpy as np
from PIL import Image
from collections import deque

# ════════════════════════════════════════════════════
#   ★  CHANGE THIS TO YOUR MAZE IMAGE FILENAME  ★
IMAGE_PATH = "maze_10.png"
# ════════════════════════════════════════════════════

OUTPUT_GIF  = "maze_solved_10.gif"
MAX_SIZE    = 600    # resize if larger (prevents memory crash on big images)
ANIM_SKIP   = 3     # every Nth step shown  (1=smoothest, 5=fastest)
FRAME_MS    = 40    # ms per frame  (40=25fps, 20=50fps)
DOT_RADIUS  = 4     # moving dot size in pixels
HOLD_FRAMES = 30    # extra frames to hold at end


def load_image(path, max_size=MAX_SIZE):
    """Load any image, flatten transparency to white, resize if too large."""
    img = Image.open(path)
    if img.mode in ('RGBA','LA') or (img.mode=='P' and 'transparency' in img.info):
        bg = Image.new('RGB', img.size, (255,255,255))
        if img.mode == 'P': img = img.convert('RGBA')
        bg.paste(img, mask=img.split()[-1] if img.mode in ('RGBA','LA') else None)
        img = bg
    else:
        img = img.convert('RGB')
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
        print(f"  Resized      : {w}x{h} → {img.size[0]}x{img.size[1]}")
    return img


def otsu_threshold(arr):
    """Compute optimal wall/path threshold automatically."""
    hist = np.bincount(arr.flatten(), minlength=256).astype(float)
    total = arr.size
    best_thresh, best_var, w0, sum0 = 0, 0, 0, 0
    sum_total = np.dot(np.arange(256), hist)
    for t in range(256):
        w0 += hist[t]
        if w0 == 0 or w0 == total: continue
        w1 = total - w0; sum0 += t * hist[t]
        m0, m1 = sum0/w0, (sum_total-sum0)/w1
        var = w0 * w1 * (m0-m1)**2
        if var > best_var: best_var, best_thresh = var, t
    return best_thresh


def find_gap_row(grid, row, c_lo, c_hi, max_ratio=0.7):
    """Find a single narrow free run in a row. Returns (start,end) or None."""
    H, W = grid.shape
    gaps, in_g, gs = [], False, 0
    for c in range(c_lo, c_hi+1):
        free = bool(0<=row<H and 0<=c<W and grid[row,c]==0)
        if free:
            if not in_g: in_g, gs = True, c
        else:
            if in_g: gaps.append((gs, c-1)); in_g = False
    if in_g: gaps.append((gs, c_hi))
    narrow = [(s,e) for s,e in gaps if (e-s+1) < (c_hi-c_lo)*max_ratio]
    return narrow[0] if len(narrow)==1 else None


def find_gap_col(grid, col, r_lo, r_hi, max_ratio=0.7):
    """Find a single narrow free run in a column. Returns (start,end) or None."""
    H, W = grid.shape
    gaps, in_g, gs = [], False, 0
    for r in range(r_lo, r_hi+1):
        free = bool(0<=r<H and 0<=col<W and grid[r,col]==0)
        if free:
            if not in_g: in_g, gs = True, r
        else:
            if in_g: gaps.append((gs, r-1)); in_g = False
    if in_g: gaps.append((gs, r_hi))
    narrow = [(s,e) for s,e in gaps if (e-s+1) < (r_hi-r_lo)*max_ratio]
    return narrow[0] if len(narrow)==1 else None


def auto_solve(image_path):
    """Fully automatic maze solver. Returns (rgb_array, path, start, end)."""
    img = load_image(image_path)
    arr = np.array(img.convert("L"))
    H, W = arr.shape

    # 1. Binarize
    thresh = otsu_threshold(arr)
    grid   = (arr < thresh).astype(np.uint8)
    print(f"  Image        : {W}x{H}px  |  threshold: {thresh}")

    # 2. Maze bounding box
    row_den = grid.sum(axis=1)/W;  col_den = grid.sum(axis=0)/H
    r_rows  = np.where(row_den > 0.05)[0]
    c_cols  = np.where(col_den > 0.05)[0]
    if len(r_rows)==0 or len(c_cols)==0:
        raise RuntimeError("No walls detected. Check that the maze has dark walls on a light background.")
    r_min, r_max = int(r_rows[0]), int(r_rows[-1])
    c_min, c_max = int(c_cols[0]), int(c_cols[-1])
    print(f"  Maze bounds  : rows {r_min}-{r_max}, cols {c_min}-{c_max}")

    # 3. Find entrance/exit — scan all 4 edges for a single narrow gap
    enter_gap = exit_gap = enter_row = exit_row = None
    enter_side = exit_side = None
    SCAN = 80

    for r in range(r_min, min(r_min+SCAN, H)):        # top
        g = find_gap_row(grid, r, c_min+2, c_max-2)
        if g: enter_row,enter_gap,enter_side=r,g,'top'; break
    for r in range(r_max, max(r_max-SCAN,0), -1):     # bottom
        g = find_gap_row(grid, r, c_min+2, c_max-2)
        if g and r!=enter_row: exit_row,exit_gap,exit_side=r,g,'bot'; break
    if not enter_gap:                                  # left
        g = find_gap_col(grid, c_min, r_min+2, r_max-2)
        if g: enter_gap,enter_side=g,'left'
    if not exit_gap:                                   # right
        g = find_gap_col(grid, c_max, r_min+2, r_max-2)
        if g: exit_gap,exit_side=g,'right'
    if not exit_gap:                                   # left as exit
        g = find_gap_col(grid, c_min, r_min+2, r_max-2)
        if g and enter_side!='left': exit_gap,exit_side=g,'left'

    if not enter_gap or not exit_gap:
        raise RuntimeError(
            "Could not auto-detect entrance/exit.\n"
            "Make sure the maze has ONE clear opening on each of two border edges.\n"
            "The image should have dark walls on a white/light background."
        )
    print(f"  Entrance     : {enter_side} side, gap {enter_gap}")
    print(f"  Exit         : {exit_side} side, gap {exit_gap}")

    # 4. Seal virtual border (keeps BFS strictly inside the maze)
    sealed = grid.copy()

    def open_gap_row(row, gap):
        sealed[row, :] = 1
        sealed[row, gap[0]:gap[1]+1] = 0
        return (row, (gap[0]+gap[1])//2)

    def open_gap_col(col, gap):
        sealed[:, col] = 1
        sealed[gap[0]:gap[1]+1, col] = 0
        return ((gap[0]+gap[1])//2, col)

    start = open_gap_row(r_min, enter_gap) if enter_side=='top'  else \
            open_gap_row(r_max, enter_gap) if enter_side=='bot'  else \
            open_gap_col(c_min, enter_gap) if enter_side=='left' else \
            open_gap_col(c_max, enter_gap)

    end   = open_gap_row(r_min, exit_gap) if exit_side=='top'  else \
            open_gap_row(r_max, exit_gap) if exit_side=='bot'  else \
            open_gap_col(c_min, exit_gap) if exit_side=='left' else \
            open_gap_col(c_max, exit_gap)

    # Seal remaining edges
    if enter_side!='left'  and exit_side!='left':  sealed[:, c_min] = 1
    if enter_side!='right' and exit_side!='right': sealed[:, c_max] = 1
    if enter_side!='top'   and exit_side!='top':   sealed[r_min, :] = 1
    if enter_side!='bot'   and exit_side!='bot':   sealed[r_max, :] = 1

    print(f"  Start pixel  : {start}  |  End pixel: {end}")

    # 5. BFS — shortest path guaranteed
    q = deque([start]); visited = {start: None}
    while q:
        r, c = q.popleft()
        if (r,c)==end: break
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if r_min<=nr<=r_max and c_min<=nc<=c_max:
                if sealed[nr,nc]==0 and (nr,nc) not in visited:
                    visited[(nr,nc)]=(r,c); q.append((nr,nc))

    if end not in visited:
        raise RuntimeError(
            "BFS found no path!\n"
            "The maze may be unsolvable, or the entrance/exit were mis-detected."
        )

    path, node = [], end
    while node: path.append(node); node=visited[node]
    path.reverse()
    print(f"  Path length  : {len(path)} steps  ✓")
    return np.array(img), path, start, end


def draw_dot(arr, row, col, color, radius):
    for dr in range(-radius, radius+1):
        for dc in range(-radius, radius+1):
            if dr*dr+dc*dc <= radius*radius:
                nr, nc = row+dr, col+dc
                if 0<=nr<arr.shape[0] and 0<=nc<arr.shape[1]:
                    arr[nr, nc] = color


def make_gif(image_path, out_gif=OUTPUT_GIF):
    """Solve maze and save animated GIF."""
    print(f"\n{'='*54}\n  Maze Solver  —  {image_path}\n{'='*54}")

    base_arr, path, start, end = auto_solve(image_path)
    sub = path[::ANIM_SKIP]
    print(f"  Rendering    : {len(sub)} frames @ {1000//FRAME_MS} fps ...")

    # Memory-efficient incremental rendering:
    # Keep ONE canvas, paint trail pixel-by-pixel as dot moves.
    # This avoids rebuilding the full trail every frame (no memory crash).
    canvas = base_arr.copy()
    draw_dot(canvas, start[0], start[1], [0, 230, 0],   5)   # green START
    draw_dot(canvas, end[0],   end[1],   [30, 120, 255], 5)  # blue END

    frames = []
    prev_r = prev_c = None

    for r, c in sub:
        if prev_r is not None:
            canvas[prev_r, prev_c] = [0, 200, 80]   # paint trail green

        frame = canvas.copy()
        draw_dot(frame, r, c, [255, 50, 50], DOT_RADIUS)     # red dot
        draw_dot(frame, start[0], start[1], [0, 230, 0],   5)
        draw_dot(frame, end[0],   end[1],   [30, 120, 255], 5)
        frames.append(Image.fromarray(frame.astype(np.uint8)))
        prev_r, prev_c = r, c

    for _ in range(HOLD_FRAMES):
        frames.append(frames[-1])

    frames[0].save(out_gif, save_all=True, append_images=frames[1:],
                   duration=FRAME_MS, loop=0)
    print(f"\n  ✅  Saved: {out_gif}  ({len(frames)} frames, {len(path)} steps)")
    print(f"{'='*54}\n")


if __name__ == "__main__":
    image = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    make_gif(image)
