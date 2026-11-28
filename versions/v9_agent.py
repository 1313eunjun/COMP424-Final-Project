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

        # Enable only during local experiments
        self.debug = False
        # Precompute evaluation weights
        self.line_weights = (0, 5, 25, 120, 100000)
        self.reserve_weights = (1, 2, 4)

        # Precompute winning line coordinates
        self.lines = [
            tuple((int(r), int(c)) for r, c in line)
            for line in LINES[WIN_LENGTH]
        ]

    def step(self, board, reserves, player, opponent):
        # Leave a safety margin for the time limit
        start = time.perf_counter()
        deadline = start + 1.8

        # Reset statistics for the current turn
        self.nodes = 0
        self.cutoffs = 0
        self.generated_moves = 0
        self.completed_depth = 0
        self.cache_hits = 0

        # Reset the cache for each turn
        self.transposition_table.clear()

        # Generate all legal moves
        moves = get_valid_moves(board, reserves, player)
        self.generated_moves += len(moves)

        if not moves:
            return None

        # Keep a legal fallback move
        best_move = moves[0]
        depth = 1

        while time.perf_counter() < deadline:

            # Search the previous best move first
            ordered_moves = [best_move] + [
                move for move in moves
                if move is not best_move
            ]

            try:
                move, score = self.search_depth(
                    board, reserves, player, opponent,
                    ordered_moves, depth, deadline
                )

            except TimeoutError:
                # Discard the incomplete iteration
                break

            # Save the completed search result
            best_move = move
            self.completed_depth = depth

            # Stop if a forced win is found
            if score == 100000:
                break

            depth += 1

        # Display statistics for local experiments
        if self.debug:
            elapsed = time.perf_counter() - start

            print(
                f"Depth: {self.completed_depth} | "
                f"Nodes: {self.nodes} | "
                f"Cutoffs: {self.cutoffs} | "
                f"Generated moves: {self.generated_moves} | "
                f"Cache hits: {self.cache_hits} | "
                f"Cache size: {len(self.transposition_table)} | "
                f"Time: {elapsed:.3f}s"
            )

        return best_move


    def search_depth(self, board, reserves, player,
                     opponent, moves, depth, deadline):

        # Initialize the root search
        best_move = moves[0]
        best_score = float("-inf")

        alpha = float("-inf")
        beta = float("inf")

        for move in moves:

            # Stop the iteration if the time limit is reached
            if time.perf_counter() >= deadline:
                raise TimeoutError

            # Simulate the move on a copied state
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)

            # Evaluate the move using alpha-beta search
            score = self.minimax(
                b, r, depth - 1,
                opponent, player,
                alpha, beta, deadline
            )

            # Update the best move at the current depth
            if score > best_score:
                best_score = score
                best_move = move

            # Update the root alpha value
            alpha = max(alpha, best_score)

            # Stop if no better score is possible
            if score == 100000:
                return best_move, best_score

        return best_move, best_score

    def order_moves(self, board, reserves, moves,
                    current_player, player, deadline):

        # Store moves with their estimated scores
        ranked_moves = []

        for move in moves:

            if time.perf_counter() >= deadline:
                raise TimeoutError

            # Simulate the move
            b, r = copy_state(board, reserves)
            execute_move(b, r, current_player, move)

            # Prioritize terminal states
            winner = check_winner(b, current_player)

            if winner == player:
                score = 100000

            elif winner == 3 - player:
                score = -100000

            else:
                # Estimate the quality of the resulting position
                score = self.evaluate(b, r, player)

            # Keep the simulated state to avoid copying it again
            ranked_moves.append((score, b, r))

        # MAX prefers high scores, MIN prefers low scores
        ranked_moves.sort(
            key=lambda item: item[0],
            reverse=(current_player == player)
        )

        return ranked_moves

    
    def minimax(self, board, reserves, depth,
                current_player, player,
                alpha, beta, deadline):

        # Check the time limit
        if time.perf_counter() >= deadline:
            raise TimeoutError

        self.nodes += 1

        opponent = 3 - player
        last_mover = 3 - current_player

        # Check terminal states
        winner = check_winner(board, last_mover)

        if winner == player:
            return 100000

        if winner == opponent:
            return -100000

        # Create a key using the complete game state
        key = (
            board.tobytes(),
            reserves.tobytes(),
            current_player,
            depth
        )

        # Look for an existing search result
        entry = self.transposition_table.get(key)

        if entry is not None:
            cached_score, flag = entry
            self.cache_hits += 1

            # Reuse an exact minimax value
            if flag == "EXACT":
                return cached_score

            # A cached lower bound can cause a cutoff
            if flag == "LOWERBOUND":
                if cached_score >= beta:
                    self.cutoffs += 1
                    return cached_score

            # A cached upper bound can cause a cutoff
            elif flag == "UPPERBOUND":
                if cached_score <= alpha:
                    self.cutoffs += 1
                    return cached_score

        # Save the original alpha-beta search window
        original_alpha = alpha
        original_beta = beta

        # Generate all legal moves
        moves = get_valid_moves(
            board, reserves, current_player
        )

        self.generated_moves += len(moves)

        # A player with no legal moves loses
        if not moves:
            if current_player == player:
                return -100000
            return 100000

        # Evaluate and cache non-terminal leaf nodes
        if depth == 0:
            score = self.evaluate(board, reserves, player)

            if len(self.transposition_table) < self.cache_limit:
                self.transposition_table[key] = (
                    score, "EXACT"
                )

            return score

        # Order moves at deeper internal nodes
        if depth >= 2:
            children = self.order_moves(
                board, reserves, moves,
                current_player, player, deadline
            )
        else:
            children = None

        maximizing = current_player == player

        if maximizing:
            best_score = float("-inf")
        else:
            best_score = float("inf")

        for i in range(len(moves)):

            if time.perf_counter() >= deadline:
                raise TimeoutError

            if children is not None:
                # Reuse states generated during move ordering
                _, b, r = children[i]

            else:
                b, r = copy_state(board, reserves)

                execute_move(
                    b, r, current_player, moves[i]
                )

            # Recursively search the child position
            score = self.minimax(
                b, r, depth - 1,
                3 - current_player, player,
                alpha, beta, deadline
            )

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

        # Determine the type of search result
        if best_score <= original_alpha:
            flag = "UPPERBOUND"

        elif best_score >= original_beta:
            flag = "LOWERBOUND"

        else:
            flag = "EXACT"

        # Store the completed search result
        if len(self.transposition_table) < self.cache_limit:
            self.transposition_table[key] = (
                best_score, flag
            )

        return best_score

    
    def evaluate(self, board, reserves, player):
        # Extract visible piece information
        owners, sizes = top_view(board)
        opponent = 3 - player

        # Convert arrays for repeated scalar access
        owners = owners.tolist()
        sizes = sizes.tolist()

        score = 0

        # Reuse precomputed line weights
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

                # Ignore lines containing an obstacle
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

            # Reward our potential winning lines
            if opp_count == 0:
                score += line_weights[my_count]

            elif opp_large == 0:
                score += 0.25 * line_weights[my_count]

            # Penalize the opponent's potential winning lines
            if my_count == 0:
                score -= line_weights[opp_count]

            elif my_large == 0:
                score -= 0.25 * line_weights[opp_count]

            # Reward control of multiple winning lines
            score += my_count - opp_count

        # 2. Piece strength
        piece_score = 0

        for owner_row, size_row in zip(owners, sizes):
            for owner, size in zip(owner_row, size_row):

                if owner == player:
                    piece_score += size + 1

                elif owner == opponent:
                    piece_score -= size + 1

        score += 2 * piece_score

        # 3. Reserve evaluation
        reserve_score = 0

        for size, weight in enumerate(self.reserve_weights):
            reserve_score += weight * (
                int(reserves[player, size])
                - int(reserves[opponent, size])
            )

        score += 0.5 * reserve_score

        return float(score)