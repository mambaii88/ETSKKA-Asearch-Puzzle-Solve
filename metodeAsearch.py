import heapq
import time
import os
import tracemalloc

# ==================================
# BAGIAN 1: UTILITAS DASAR
# ==================================

def flatten(state):
    """Mengubah list 2D menjadi tuple 1D."""
    return tuple([item for sublist in state for item in sublist])

def find_blank_positions(state):
    """Mencari posisi kotak kosong (0)."""
    return [(i, j) for i in range(len(state)) for j in range(len(state[0])) if state[i][j] == 0]

def manhattan_distance(state, goal_flat):
    """Heuristik Manhattan distance."""
    distance = 0
    n = len(state)
    for i in range(n):
        for j in range(n):
            val = state[i][j]
            if val != 0:
                gi, gj = divmod(goal_flat.index(val), n)
                distance += abs(gi - i) + abs(gj - j)
    return distance

BARRIERS = {
    frozenset([(0,0), (0,1)])
}

def get_neighbors(state, with_barrier=False):
    """Mendapatkan semua kemungkinan langkah berikutnya."""
    n = len(state)
    blanks = find_blank_positions(state)
    moves = []
    directions = [(0,1), (0,-1), (1,0), (-1,0)]
    mutable_state = [list(row) for row in state]

    for bi, bj in blanks:
        for di, dj in directions:
            ni, nj = bi + di, bj + dj
            if 0 <= ni < n and 0 <= nj < n:
                if with_barrier and frozenset([(bi, bj), (ni, nj)]) in BARRIERS:
                    continue
                mutable_state[bi][bj], mutable_state[ni][nj] = mutable_state[ni][nj], mutable_state[bi][bj]
                moves.append(tuple(map(tuple, mutable_state)))
                mutable_state[bi][bj], mutable_state[ni][nj] = mutable_state[ni][nj], mutable_state[bi][bj]
    return moves

def reconstruct_path(came_from, current):
    """Membangun kembali jalur solusi dari akhir ke awal."""
    path = [list(map(list, current))]
    while current in came_from:
        current = came_from[current]
        path.append(list(map(list, current)))
    path.reverse()
    return path

# ==================================
# BAGIAN 2: ALGORITMA A* (A-STAR)
# ==================================

def a_star_search(start, goal, with_barrier=False):
    """Algoritma A* untuk menemukan solusi optimal (langkah terpendek)."""
    start_time = time.time()
    start_tuple = tuple(map(tuple, start))
    goal_tuple = tuple(map(tuple, goal))
    goal_flat = flatten(goal_tuple)
    
    g_scores = {start_tuple: 0}
    h_start = manhattan_distance(start_tuple, goal_flat)
    frontier = [(h_start, start_tuple)]
    
    came_from = {}
    nodes_expanded = 0

    while frontier:
        f_score, current = heapq.heappop(frontier)
        nodes_expanded += 1
        
        if current == goal_tuple:
            elapsed = time.time() - start_time
            return reconstruct_path(came_from, current), nodes_expanded, elapsed
        
        for neighbor in get_neighbors(current, with_barrier):
            tentative_g_score = g_scores[current] + 1
            if tentative_g_score < g_scores.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_scores[neighbor] = tentative_g_score
                h = manhattan_distance(neighbor, goal_flat)
                f_score_new = tentative_g_score + h
                heapq.heappush(frontier, (f_score_new, neighbor))
    return None, nodes_expanded, time.time() - start_time

# ==================================
# BAGIAN 3: EKSEKUSI UTAMA DAN LAPORAN
# ==================================

if __name__ == '__main__':
    # Definisi Level Puzzle
    easy_start = [[2,5,6], [1,3,8],[7,4,0]]
    easy_goal = [[1,2,3],[4,5,6],[7,8,0]]
    normal_start = [[2,3,8,6],[1,10,5,4],[0,9,7,12],[13,14,11,15]]
    normal_goal = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,0]]
    hard_start = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,0,14,0]]
    hard_goal = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,0,0]]

    levels = {
        "Easy": (easy_start, easy_goal, False, "Easy (3x3)"),
        "Normal": (normal_start, normal_goal, False, "Normal (4x4)"),
        "Hard": (hard_start, hard_goal, True, "Hard (4x4, Barrier)")
    }

    # List untuk menyimpan hasil dari setiap level
    results = []

    # Loop untuk menjalankan setiap level
    for level_key in levels:
        start, goal, barrier, name = levels[level_key]
        
        print(f"▶ Menyelesaikan level {name}...")
        
        tracemalloc.start()
        path, nodes, elapsed = a_star_search(start, goal, with_barrier=barrier)
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_kb = peak_mem / 1024
        
        if path:
            steps = len(path) - 1
            results.append((name, steps, nodes, elapsed, peak_mem_kb))
        else:
            results.append((name, "Gagal", nodes, elapsed, peak_mem_kb))

    # Membersihkan layar dan menampilkan tabel laporan akhir
    os.system('cls' if os.name == 'nt' else 'clear')
    print("===== REKAP HASIL AKHIR A* SEARCH =====\n")
    print(f"{'Level':<25} | {'Langkah (Steps)':<15} | {'Node Expanded':<15} | {'Waktu (detik)':>15} | {'Memori (KB)':>15}")
    print("-" * 95)
    
    for name, steps, nodes, elapsed, memory in results:
        print(f"{name:<25} | {str(steps):<15} | {nodes:<15} | {elapsed:15.4f} | {memory:15.2f}")
    
    print("\n✅ Semua level telah selesai dijalankan.")