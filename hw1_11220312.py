import sys
import time
import argparse
from pathlib import Path

# 讓 engine 在任何工作目錄下執行時，都能找到同資料夾的 common.py。
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    EMPTY, BLACK, WHITE,
    opponent, in_bounds, board_full,
    occupied_neighbors, is_empty_board,
    is_legal_move, legal_moves, is_win_after_move,
)

DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]
WIN_SCORE = 1_000_000_000
INF = 10**18
TIME_LIMIT_DEFAULT = 4.85

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
TT_MAX_ENTRIES = 220_000
EVAL_CACHE_MAX_ENTRIES = 220_000
TIME_CHECK_INTERVAL = 1024
EVAL_CLAMP_ABS = 220_000_000

TT = {}
EVAL_CACHE = {}
ZOBRIST = None
ZOBRIST_SIDE = None
NODE_COUNTER = 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=4, help="max iterative depth")
    parser.add_argument("--max-candidates", type=int, default=14, help="candidate move cap")
    parser.add_argument("--neighbor-radius", type=int, default=2, help="generate moves near existing stones")
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT_DEFAULT, help="per-move time budget in seconds (<=5.0)")
    return parser.parse_args()


ARGS = parse_args()


def _next_u64(state: int):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF, state


def init_zobrist(size: int):
    global ZOBRIST, ZOBRIST_SIDE

    if ZOBRIST is not None and len(ZOBRIST) == size:
        return

    seed = 0x6A09E667F3BCC909
    table = [[[0, 0, 0] for _ in range(size)] for _ in range(size)]

    for y in range(size):
        for x in range(size):
            table[y][x][BLACK], seed = _next_u64(seed)
            table[y][x][WHITE], seed = _next_u64(seed)

    side_black, seed = _next_u64(seed)
    side_white, seed = _next_u64(seed)

    ZOBRIST = table
    ZOBRIST_SIDE = {
        BLACK: side_black,
        WHITE: side_white,
    }


def compute_board_hash(board) -> int:
    init_zobrist(len(board))
    h = 0
    for y, row in enumerate(board):
        for x, cell in enumerate(row):
            if cell != EMPTY:
                h ^= ZOBRIST[y][x][cell]
    return h


def position_key(board_hash: int, turn_color: int) -> int:
    return board_hash ^ ZOBRIST_SIDE[turn_color]


def evaluate_cached(board, player: int, board_hash: int) -> int:
    key = (board_hash, player)
    cached = EVAL_CACHE.get(key)
    if cached is not None:
        return cached

    score = evaluate(board, player)
    if len(EVAL_CACHE) >= EVAL_CACHE_MAX_ENTRIES:
        EVAL_CACHE.clear()
    EVAL_CACHE[key] = score
    return score


def check_timeout(deadline: float):
    global NODE_COUNTER
    NODE_COUNTER += 1
    if (NODE_COUNTER & (TIME_CHECK_INTERVAL - 1)) == 0 and time.perf_counter() >= deadline:
        raise TimeoutError


def read_board_from_stream(stream, size: int):
    line = stream.readline()
    if not line:
        raise EOFError("unexpected EOF while waiting for BOARD")
    if line.strip() != "BOARD":
        raise ValueError(f"expected BOARD, got: {line.strip()}")

    board = []
    for _ in range(size):
        row_line = stream.readline()
        if not row_line:
            raise EOFError("unexpected EOF while reading board rows")
        row = list(map(int, row_line.strip().split()))
        if len(row) != size:
            raise ValueError(f"invalid board row length: {len(row)} != {size}")
        board.append(row)

    end_line = stream.readline()
    if not end_line:
        raise EOFError("unexpected EOF while waiting for END_BOARD")
    if end_line.strip() != "END_BOARD":
        raise ValueError(f"expected END_BOARD, got: {end_line.strip()}")

    return board


def count_run(board, x: int, y: int, dx: int, dy: int, color: int) -> int:
    size = len(board)
    cnt = 0
    cx, cy = x + dx, y + dy
    while in_bounds(cx, cy, size) and board[cy][cx] == color:
        cnt += 1
        cx += dx
        cy += dy
    return cnt


def segment_score(length: int, open_ends: int) -> int:
    if length >= 5:
        return 10_000_000
    if length == 4:
        if open_ends == 2:
            return 1_000_000
        if open_ends == 1:
            return 100_000
    elif length == 3:
        if open_ends == 2:
            return 10_000
        if open_ends == 1:
            return 1_000
    elif length == 2:
        if open_ends == 2:
            return 300
        if open_ends == 1:
            return 50
    elif length == 1:
        if open_ends == 2:
            return 10
    return 0


def local_line_value(board, x: int, y: int, color: int) -> int:
    size = len(board)
    total = 0

    for dx, dy in DIRECTIONS:
        left = count_run(board, x, y, -dx, -dy, color)
        right = count_run(board, x, y, dx, dy, color)
        length = 1 + left + right

        lx = x - (left + 1) * dx
        ly = y - (left + 1) * dy
        rx = x + (right + 1) * dx
        ry = y + (right + 1) * dy

        open_ends = 0
        if in_bounds(lx, ly, size) and board[ly][lx] == EMPTY:
            open_ends += 1
        if in_bounds(rx, ry, size) and board[ry][rx] == EMPTY:
            open_ends += 1

        total += segment_score(length, open_ends)

    return total


def score_color(board, color: int) -> int:
    size = len(board)
    total = 0

    for y in range(size):
        for x in range(size):
            if board[y][x] != color:
                continue

            for dx, dy in DIRECTIONS:
                px, py = x - dx, y - dy
                if in_bounds(px, py, size) and board[py][px] == color:
                    continue

                length = 0
                cx, cy = x, y
                while in_bounds(cx, cy, size) and board[cy][cx] == color:
                    length += 1
                    cx += dx
                    cy += dy

                open_ends = 0
                if in_bounds(px, py, size) and board[py][px] == EMPTY:
                    open_ends += 1
                if in_bounds(cx, cy, size) and board[cy][cx] == EMPTY:
                    open_ends += 1

                total += segment_score(length, open_ends)

    return total


def evaluate(board, player: int) -> int:
    mine = score_color(board, player)
    opp = score_color(board, opponent(player))
    score = mine - int(opp * 1.4)

    if score > EVAL_CLAMP_ABS:
        return EVAL_CLAMP_ABS
    if score < -EVAL_CLAMP_ABS:
        return -EVAL_CLAMP_ABS
    return score


def generate_candidate_moves(board, radius: int):
    size = len(board)

    if is_empty_board(board):
        c = size // 2
        return [(c, c)]

    moves = set()
    for y in range(size):
        for x in range(size):
            if board[y][x] == EMPTY:
                continue
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx, ny = x + dx, y + dy
                    if in_bounds(nx, ny, size) and board[ny][nx] == EMPTY:
                        moves.add((nx, ny))

    return list(moves)


def is_immediate_winning_move(board, x: int, y: int, color: int) -> bool:
    if not is_legal_move(board, x, y, color):
        return False
    board[y][x] = color
    won = is_win_after_move(board, x, y, color)
    board[y][x] = EMPTY
    return won



def move_priority(board, x: int, y: int, player: int) -> int:
    size = len(board)
    center = size // 2
    opp = opponent(player)

    # 非法著法不應進入排序，但仍加保險。
    if not is_legal_move(board, x, y, player):
        return -INF

    # 自己下了就直接贏
    board[y][x] = player
    self_win = is_win_after_move(board, x, y, player)
    self_score = local_line_value(board, x, y, player)
    board[y][x] = EMPTY
    if self_win:
        return 10**12

    # 這格是否是對手的合法立即致勝點（可用來堵）
    opp_can_win = is_immediate_winning_move(board, x, y, opp)
    if is_legal_move(board, x, y, opp):
        board[y][x] = opp
        block_score = local_line_value(board, x, y, opp)
        board[y][x] = EMPTY
    else:
        block_score = 0

    n1 = occupied_neighbors(board, x, y, radius=1)
    n2 = occupied_neighbors(board, x, y, radius=2)
    center_bonus = size - (abs(x - center) + abs(y - center))

    return (
        (10**11 if opp_can_win else 0) +
        self_score * 4 +
        block_score * 3 +
        n1 * 100 +
        n2 * 20 +
        center_bonus
    )


def ordered_moves(board, player: int, max_candidates: int, radius: int, tt_move=None):
    raw_moves = generate_candidate_moves(board, radius=radius)
    moves = [(x, y) for x, y in raw_moves if is_legal_move(board, x, y, player)]

    if not moves:
        moves = legal_moves(board, player)

    scored = []
    for x, y in moves:
        scored.append((move_priority(board, x, y, player), x, y))
    scored.sort(reverse=True)

    ordered = [(x, y) for _, x, y in scored]
    if tt_move is not None and tt_move in ordered:
        idx = ordered.index(tt_move)
        if idx > 0:
            ordered[0], ordered[idx] = ordered[idx], ordered[0]

    if max_candidates <= 0 or len(ordered) <= max_candidates:
        return ordered

    selected = ordered[:max_candidates]
    selected_set = set(selected)

    # Keep urgent tactical moves even when they fall outside the nominal cap.
    urgent_cap = max_candidates + 4
    for pr, x, y in scored:
        if pr < 10**11:
            break
        mv = (x, y)
        if mv not in selected_set:
            selected.append(mv)
            selected_set.add(mv)
            if len(selected) >= urgent_cap:
                return selected

    # If we cut through ties, keep a small number of equal-priority moves.
    cutoff_pr = scored[max_candidates - 1][0]
    extra = 0
    for i in range(max_candidates, len(scored)):
        pr, x, y = scored[i]
        if pr != cutoff_pr:
            break
        mv = (x, y)
        if mv not in selected_set:
            selected.append(mv)
            selected_set.add(mv)
            extra += 1
        if extra >= 2 or len(selected) >= urgent_cap:
            break

    return selected


def node_profile(depth: int, ply: int, root_max_candidates: int, root_radius: int):
    if ply == 0:
        return root_max_candidates, root_radius
    if ply == 1:
        return max(8, root_max_candidates - 2), root_radius
    if ply == 2:
        return max(6, root_max_candidates // 2), max(1, root_radius - 1)
    return max(5, root_max_candidates // 2), 1


def alphabeta(board, board_hash: int, depth: int, alpha: int, beta: int,
              turn_color: int, my_color: int, deadline: float,
              root_max_candidates: int, root_radius: int, ply: int = 0):
    if time.perf_counter() >= deadline:
        raise TimeoutError

    check_timeout(deadline)

    key = position_key(board_hash, turn_color)
    tt_entry = TT.get(key)
    tt_move = None
    alpha_orig = alpha
    beta_orig = beta

    if tt_entry is not None:
        entry_depth, entry_flag, entry_score, entry_move = tt_entry
        tt_move = entry_move

        if entry_depth >= depth:
            if entry_flag == TT_EXACT:
                return entry_score, entry_move
            if entry_flag == TT_LOWER:
                alpha = max(alpha, entry_score)
            elif entry_flag == TT_UPPER:
                beta = min(beta, entry_score)

            if alpha >= beta:
                return entry_score, entry_move

    if depth == 0 or board_full(board):
        return evaluate_cached(board, my_color, board_hash), None

    max_candidates, radius = node_profile(depth, ply, root_max_candidates, root_radius)
    moves = ordered_moves(
        board,
        turn_color,
        max_candidates=max_candidates,
        radius=radius,
        tt_move=tt_move,
    )
    if not moves:
        return evaluate_cached(board, my_color, board_hash), None

    maximizing = (turn_color == my_color)
    best_move = moves[0]

    if maximizing:
        best_val = -INF
        for x, y in moves:
            if time.perf_counter() >= deadline:
                raise TimeoutError

            board[y][x] = turn_color
            next_hash = board_hash ^ ZOBRIST[y][x][turn_color]

            if is_win_after_move(board, x, y, turn_color):
                val = WIN_SCORE - ply
            else:
                val, _ = alphabeta(
                    board,
                    next_hash,
                    depth - 1,
                    alpha,
                    beta,
                    opponent(turn_color),
                    my_color,
                    deadline,
                    root_max_candidates,
                    root_radius,
                    ply + 1,
                )

            board[y][x] = EMPTY

            if val > best_val:
                best_val = val
                best_move = (x, y)

            alpha = max(alpha, best_val)
            if alpha >= beta:
                break

        if best_val <= alpha_orig:
            flag = TT_UPPER
        elif best_val >= beta_orig:
            flag = TT_LOWER
        else:
            flag = TT_EXACT

        if len(TT) >= TT_MAX_ENTRIES:
            TT.clear()
        TT[key] = (depth, flag, best_val, best_move)
        return best_val, best_move

    best_val = INF
    for x, y in moves:
        if time.perf_counter() >= deadline:
            raise TimeoutError

        board[y][x] = turn_color
        next_hash = board_hash ^ ZOBRIST[y][x][turn_color]

        if is_win_after_move(board, x, y, turn_color):
            val = -WIN_SCORE + ply
        else:
            val, _ = alphabeta(
                board,
                next_hash,
                depth - 1,
                alpha,
                beta,
                opponent(turn_color),
                my_color,
                deadline,
                root_max_candidates,
                root_radius,
                ply + 1,
            )

        board[y][x] = EMPTY

        if val < best_val:
            best_val = val
            best_move = (x, y)

        beta = min(beta, best_val)
        if alpha >= beta:
            break

    if best_val <= alpha_orig:
        flag = TT_UPPER
    elif best_val >= beta_orig:
        flag = TT_LOWER
    else:
        flag = TT_EXACT

    if len(TT) >= TT_MAX_ENTRIES:
        TT.clear()
    TT[key] = (depth, flag, best_val, best_move)
    return best_val, best_move


def choose_move(board, my_color: int, max_depth: int, max_candidates: int, radius: int, time_limit: float):
    size = len(board)
    if is_empty_board(board):
        c = size // 2
        return c, c

    legal_now = legal_moves(board, my_color)
    if not legal_now:
        raise RuntimeError("no legal moves available")

    my_win_moves = [(x, y) for (x, y) in legal_now if is_immediate_winning_move(board, x, y, my_color)]
    if my_win_moves:
        return max(my_win_moves, key=lambda m: move_priority(board, m[0], m[1], my_color))

    opp = opponent(my_color)
    opp_legal = legal_moves(board, opp)
    opp_win_moves = [(x, y) for (x, y) in opp_legal if is_immediate_winning_move(board, x, y, opp)]
    if opp_win_moves:
        blockers = [(x, y) for (x, y) in opp_win_moves if is_legal_move(board, x, y, my_color)]
        if blockers:
            return max(blockers, key=lambda m: move_priority(board, m[0], m[1], my_color))

    moves = ordered_moves(board, my_color, max_candidates=max_candidates, radius=radius)
    if not moves:
        return legal_now[0]

    init_zobrist(size)
    board_hash = compute_board_hash(board)

    global NODE_COUNTER
    NODE_COUNTER = 0
    if len(EVAL_CACHE) >= EVAL_CACHE_MAX_ENTRIES:
        EVAL_CACHE.clear()

    hard_limit = max(0.05, min(5.0, time_limit))
    deadline = time.perf_counter() + hard_limit

    best_move = moves[0]
    best_score = -INF

    search_depth = max(1, max_depth)
    for depth in range(1, search_depth + 1):
        if time.perf_counter() >= deadline:
            break

        try:
            score, move = alphabeta(
                board,
                board_hash,
                depth,
                -INF,
                INF,
                my_color,
                my_color,
                deadline,
                max_candidates,
                radius,
                ply=0,
            )
            if move is not None:
                best_move = move
                best_score = score
            if best_score >= WIN_SCORE - 8:
                break
        except TimeoutError:
            break

    return best_move


def main():
    board_size = None
    my_color = None

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue

        parts = line.split()

        if parts[0] == "START":
            board_size = int(parts[1])
            role = parts[2].upper()
            my_color = BLACK if role == "BLACK" else WHITE
            init_zobrist(board_size)

        elif parts[0] == "TURN":
            if board_size is None or my_color is None:
                raise RuntimeError("engine not initialized by START")

            board = read_board_from_stream(sys.stdin, board_size)
            x, y = choose_move(
                board, my_color,
                max_depth=ARGS.depth,
                max_candidates=ARGS.max_candidates,
                radius=ARGS.neighbor_radius,
                time_limit=ARGS.time_limit,
            )
            print(f"MOVE {x} {y}", flush=True)

        elif parts[0] == "END":
            break


if __name__ == "__main__":
    main()
