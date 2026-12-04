"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"

        # Search statistics
        self.nodes = 0
        self.cutoffs = 0
        self.generated_moves = 0
        self.completed_depth = 0

        # Transposition table
        self.transposition_table = {}
        self.cache_hits = 0
        self.cache_limit = 50000

        self.line_weights = (0, 5, 25, 120, 100000)
        self.reserve_weights = (1, 3, 8)
        self.threat_bonus = 40
        self.double_threat_bonus = 100

        # Precompute winning line coordinates
        self.lines = [tuple((int(r), int(c)) for r, c in line) for line in LINES[WIN_LENGTH]]
        self.flat_lines = [tuple(r * 4 + c for r, c in line) for line in self.lines]
    def step(self, board, reserves, player, opponent):
        # Leave enough time for tournament execution.
        start = time.perf_counter()
        deadline = start + 1.4

        self.nodes = 0
        self.cutoffs = 0
        self.generated_moves = 0
        self.completed_depth = 0
        self.cache_hits = 0
        self.transposition_table.clear()

        moves = get_valid_moves(board, reserves, player)
        self.generated_moves += len(moves)

        if not moves:
            return None

        best_move = moves[0]
        depth = 1

        while time.perf_counter() < deadline:
            try:
                move, score, ordered_moves = self.search_depth(board, reserves, player, opponent, moves, depth, deadline)
            except Exception:
                # Keep the last completed search result.
                break

            best_move = move
            self.completed_depth = depth

            # Reuse the move ranking from the previous depth.
            moves = ordered_moves

            # Stop when a forced win is found.
            if score >= 99000:
                break
            if time.perf_counter() > deadline - 0.15:
                break           
            depth += 1

        return best_move

    def search_depth(self, board, reserves, player, opponent, moves, depth, deadline):
        best_move = moves[0]
        best_score = float("-inf")

        alpha = float("-inf")
        beta = float("inf")
        ranked_moves = []

        for move in moves:
            if time.perf_counter() >= deadline:
                raise TimeoutError

            self.make_move(board, reserves, player, move)
            try:
                score = self.minimax(board, reserves, depth - 1, opponent, player, alpha, beta, deadline, 1)
            finally:
                self.undo_move(board, reserves, player, move)
            ranked_moves.append((score, move))

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, best_score)

            # An immediate win cannot be improved.
            if score == 99999:
                return best_move, best_score, moves

        # Use the previous search scores to order the next iteration.
        ranked_moves.sort(key=lambda item: item[0], reverse=True)

        ordered_moves = [best_move]
        ordered_moves += [move for _, move in ranked_moves if move is not best_move]

        return best_move, best_score, ordered_moves

    def order_moves(self, board, reserves, moves, current_player, player, deadline):
        ranked_moves = []

        for move in moves:
            if time.perf_counter() >= deadline:
                raise TimeoutError

            # Try the move, score the result, then take it back.
            self.make_move(board, reserves, current_player, move)
            winner = self.fast_winner(board, current_player)

            if winner == player:
                score = 100000
            elif winner == 3 - player:
                score = -100000
            else:
                score = self.evaluate(board, reserves, player)

            self.undo_move(board, reserves, current_player, move)
            ranked_moves.append((score, move))

        # MAX prefers high scores, MIN prefers low scores
        ranked_moves.sort(key=lambda item: item[0], reverse=(current_player == player))

        return [move for _, move in ranked_moves]

    def has_valid_move(self, board, reserves, player):
        owners, sizes = top_view(board)
        owners = owners.tolist()
        sizes = sizes.tolist()

        min_size = 3

        # Find the smallest available destination.
        for r in range(4):
            for c in range(4):
                if owners[r][c] == OBSTACLE:
                    continue

                if owners[r][c] == EMPTY:
                    min_size = -1
                else:
                    min_size = min(min_size, sizes[r][c])

        # Check whether a reserve piece can be placed.
        for size in range(3):
            if reserves[player, size] > 0 and size > min_size:
                return True

        if not ALLOW_MOVES:
            return False

        # Check whether a board piece can be moved.
        for r in range(4):
            for c in range(4):
                if owners[r][c] == player and sizes[r][c] > min_size:
                    return True

        return False
    
    def fast_winner(self, board, mover):
        # Same result as check_winner, without numpy overhead.
        owners = []
        for row in board.tolist():
            for small, medium, large in row:
                owners.append(large if large else (medium if medium else small))
        opponent = 3 - mover
        for a, b, c, d in self.flat_lines:
            if owners[a] == opponent and owners[b] == opponent and owners[c] == opponent and owners[d] == opponent:
                return opponent
        for a, b, c, d in self.flat_lines:
            if owners[a] == mover and owners[b] == mover and owners[c] == mover and owners[d] == mover:
                return mover
        return 0
    
    def make_move(self, board, reserves, player, move):
        # Play a legal move in place (no copy, no re-validation).
        size = move.size
        if move.src is None:
            reserves[player, size] -= 1
        else:
            board[move.src[0], move.src[1], size] = 0
        board[move.dest[0], move.dest[1], size] = player

    def undo_move(self, board, reserves, player, move):
        # Exactly reverse make_move.
        size = move.size
        board[move.dest[0], move.dest[1], size] = 0
        if move.src is None:
            reserves[player, size] += 1
        else:
            board[move.src[0], move.src[1], size] = player
    
    def minimax(self, board, reserves, depth, current_player, player, alpha, beta, deadline, ply):
        if time.perf_counter() >= deadline:
            raise TimeoutError

        self.nodes += 1

        opponent = 3 - player
        last_mover = 3 - current_player

        winner = self.fast_winner(board, last_mover)

        # Prefer faster wins and delay unavoidable losses.
        if winner == player:
            return 100000 - ply

        if winner == opponent:
            return -100000 + ply

        # Include ply because terminal scores depend on distance.
        key = (board.tobytes(), reserves.tobytes(), current_player, depth, ply)
        entry = self.transposition_table.get(key)

        if entry is not None:
            cached_score, flag = entry
            self.cache_hits += 1

            if flag == "EXACT":
                return cached_score

            if flag == "LOWERBOUND":
                if cached_score >= beta:
                    self.cutoffs += 1
                    return cached_score

            elif flag == "UPPERBOUND":
                if cached_score <= alpha:
                    self.cutoffs += 1
                    return cached_score

        original_alpha = alpha
        original_beta = beta

        # Avoid generating all moves at leaf nodes.
        if depth == 0:

            score = self.evaluate(board, reserves, player)

            # Keep heuristic scores below terminal scores.
            score = max(-98000, min(98000, score))

            if len(self.transposition_table) < self.cache_limit:
                self.transposition_table[key] = (score, "EXACT")

            return score

        moves = get_valid_moves(board, reserves, current_player)
        self.generated_moves += len(moves)

        if not moves:
            if current_player == player:
                return -100000 + ply
            return 100000 - ply

        # Order moves at deeper nodes to improve pruning.
        if depth >= 2:
            moves = self.order_moves(board, reserves, moves, current_player, player, deadline)
        maximizing = current_player == player

        if maximizing:
            best_score = float("-inf")
        else:
            best_score = float("inf")

        for move in moves:
            if time.perf_counter() >= deadline:
                raise TimeoutError

            self.make_move(board, reserves, current_player, move)
            try:
                score = self.minimax(board, reserves, depth - 1, 3 - current_player, player, alpha, beta, deadline, ply + 1)
            finally:
                self.undo_move(board, reserves, current_player, move)
                
            if maximizing:
                best_score = max(best_score, score)
                alpha = max(alpha, best_score)
            else:
                best_score = min(best_score, score)
                beta = min(beta, best_score)

            # Alpha-beta pruning
            if alpha >= beta:
                self.cutoffs += 1
                break

        if best_score <= original_alpha:
            flag = "UPPERBOUND"
        elif best_score >= original_beta:
            flag = "LOWERBOUND"
        else:
            flag = "EXACT"

        if len(self.transposition_table) < self.cache_limit:
            self.transposition_table[key] = (best_score, flag)

        return best_score

    def can_complete_line(self, owners, sizes, reserves, line, target, player):
        r, c = target
        required_size = sizes[r][c]

        # Check available reserve pieces first.
        for size in range(3):
            if size > required_size:
                if reserves[player, size] > 0:
                    return True

        # Skip board movement when it is disabled.
        if not ALLOW_MOVES:
            return False

        # Estimate whether a board piece can fill the target.
        for sr in range(4):
            for sc in range(4):
                # Avoid breaking the same line.
                if (sr, sc) in line:
                    continue

                if owners[sr][sc] != player:
                    continue

                if sizes[sr][sc] > required_size:
                    return True

        return False

    def evaluate(self, board, reserves, player):
        owners, sizes = top_view(board)
        opponent = 3 - player

        # Use lists for repeated scalar access.
        owners = owners.tolist()
        sizes = sizes.tolist()

        score = 0

        # Count distinct threat targets, not duplicate lines.
        my_threats = set()
        opp_threats = set()

        line_weights = self.line_weights

        # 1. Line evaluation and position control
        for line in self.lines:
            my_count = 0
            opp_count = 0
            my_large = 0
            opp_large = 0
            blocked = False

            for r, c in line:
                owner = owners[r][c]
                size = sizes[r][c]

                # Skip blocked lines.
                if owner not in (0, 1, 2):
                    blocked = True
                    break

                if owner == player:
                    my_count += 1

                    if size == 2:
                        my_large += 1
                elif owner == opponent:
                    opp_count += 1

                    if size == 2:
                        opp_large += 1

            if blocked:
                continue

            if opp_count == 0:
                score += line_weights[my_count]
            elif opp_large == 0:
                score += 0.25 * line_weights[my_count]

            if my_count == 0:
                score -= line_weights[opp_count]
            elif my_large == 0:
                score -= 0.25 * line_weights[opp_count]

            # Reward control of multiple valid lines
            score += my_count - opp_count

            # 2. Detect potential winning threats
            if my_count == WIN_LENGTH - 1:
                for r, c in line:
                    if owners[r][c] != player:
                        if self.can_complete_line(owners, sizes, reserves, line, (r, c), player):
                            my_threats.add((r, c))

            if opp_count == WIN_LENGTH - 1:
                for r, c in line:
                    if owners[r][c] != opponent:
                        if self.can_complete_line(owners, sizes, reserves, line, (r, c), opponent):
                            opp_threats.add((r, c))

        # 3. Reward immediate and multiple threats
        score += self.threat_bonus * (len(my_threats) - len(opp_threats))

        if len(my_threats) >= 2:
            score += self.double_threat_bonus

        if len(opp_threats) >= 2:
            score -= self.double_threat_bonus

        # 4. Piece strength
        piece_score = 0

        for owner_row, size_row in zip(owners, sizes):
            for owner, size in zip(owner_row, size_row):
                if owner == player:
                    piece_score += size + 1
                elif owner == opponent:
                    piece_score -= size + 1

        score += 2 * piece_score

        # 5. Reserve management
        reserve_score = 0

        for size, weight in enumerate(self.reserve_weights):
            reserve_score += weight * (int(reserves[player, size]) - int(reserves[opponent, size]))

        score += 0.5 * reserve_score

        return float(score)