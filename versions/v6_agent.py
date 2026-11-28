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

    
    def step(self, board, reserves, player, opponent):
        # Leave a safety margin for the 2-second time limit
        start = time.perf_counter()
        deadline = start + 1.8

        # Generate all legal moves
        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        # Keep a legal fallback move
        best_move = moves[0]

        # Start searching from depth 1
        depth = 1

        while time.perf_counter() < deadline:

            try:
                move, score = self.search_depth(
                    board, reserves, player, opponent,
                    moves, depth, deadline
                )

            except TimeoutError:
                # Discard the incomplete search
                break

            # Update only after completing the entire depth
            best_move = move

            # Stop if a guaranteed win is found
            if score == 100000:
                break

            # Search one ply deeper
            depth += 1

        # Return the best move from the last completed depth
        return best_move


    def search_depth(self, board, reserves, player,
                     opponent, moves, depth, deadline):

        # Initialize the best move and alpha-beta bounds
        best_move = moves[0]
        best_score = float("-inf")

        alpha = float("-inf")
        beta = float("inf")

        for move in moves:

            # Stop the entire iteration if time runs out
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

            # Update the best move found at this depth
            if score > best_score:
                best_score = score
                best_move = move

            # Update the root alpha value
            alpha = max(alpha, best_score)

            # No better score is possible
            if score == 100000:
                return best_move, best_score

        return best_move, best_score

    def minimax(self, board, reserves, depth,
                current_player, player,
                alpha, beta, deadline):

        # Check the time limit during recursive search
        if time.perf_counter() >= deadline:
            raise TimeoutError

        opponent = 3 - player
        last_mover = 3 - current_player

        # Check terminal states, including the uncovering rule
        winner = check_winner(board, last_mover)

        if winner == player:
            return 100000

        if winner == opponent:
            return -100000

        # Generate legal moves for the player whose turn it is
        moves = get_valid_moves(
            board, reserves, current_player
        )

        # A player with no legal moves loses
        if not moves:
            if current_player == player:
                return -100000
            return 100000

        # Evaluate non-terminal states at the depth limit
        if depth == 0:
            return self.evaluate(board, reserves, player)

        # MAX player
        if current_player == player:
            best_score = float("-inf")

            for move in moves:
                b, r = copy_state(board, reserves)
                execute_move(b, r, current_player, move)

                score = self.minimax(
                    b, r, depth - 1,
                    3 - current_player, player,
                    alpha, beta, deadline
                )

                best_score = max(best_score, score)
                # Update the lower bound for MAX
                alpha = max(alpha, best_score)

                # Prune branches that cannot improve the result
                if alpha >= beta:
                    break

            return best_score

        # MIN player
        else:
            best_score = float("inf")

            for move in moves:
                b, r = copy_state(board, reserves)
                execute_move(b, r, current_player, move)

                score = self.minimax(
                    b, r, depth - 1,
                    3 - current_player, player,
                    alpha, beta, deadline
                )

                best_score = min(best_score, score)
                # Update the upper bound for MIN
                beta = min(beta, best_score)

                # Prune branches that cannot improve the result
                if alpha >= beta:
                    break

            return best_score

    def evaluate(self, board, reserves, player):
        # Extract the owner and size of each visible top piece
        owners, sizes = top_view(board)
        opponent = 3 - player

        score = 0

        # 1. Line evaluation
        line_weights = [0, 5, 25, 120, 100000]

        for line in LINES[WIN_LENGTH]:
            cells = [(int(r), int(c)) for r, c in line]

            # Skip lines containing an obstacle
            if any(owners[r, c] not in (0, 1, 2)
                   for r, c in cells):
                continue

            # Count visible pieces and large pieces in each line
            my_count = 0
            opp_count = 0
            my_large = 0
            opp_large = 0

            for r, c in cells:
                if owners[r, c] == player:
                    my_count += 1

                    if sizes[r, c] == 2:
                        my_large += 1

                elif owners[r, c] == opponent:
                    opp_count += 1

                    if sizes[r, c] == 2:
                        opp_large += 1

            # Reward open lines with no opponent pieces
            if opp_count == 0:
                score += line_weights[my_count]

            # Give partial credit to lines with coverable opponents
            elif opp_large == 0:
                score += 0.25 * line_weights[my_count]

            # Evaluate opponent's potential winning line
            if my_count == 0:
                score -= line_weights[opp_count]

            # Apply a smaller penalty to partially blocked lines
            elif my_large == 0:
                score -= 0.25 * line_weights[opp_count]

            # 2. Position control
            score += my_count
            score -= opp_count

        # 3. Piece strength
        # Small = 1, Medium = 2, Large = 3
        # Larger pieces are harder to cover
        my_piece_score = np.sum(
            (sizes + 1)[owners == player]
        )

        opp_piece_score = np.sum(
            (sizes + 1)[owners == opponent]
        )

        score += 2 * (my_piece_score - opp_piece_score)

        # 4. Reserve evaluation
        # Remaining large pieces provide more flexibility
        reserve_weights = np.array([1, 2, 4])

        my_reserve = np.sum(
            reserves[player] * reserve_weights
        )

        opp_reserve = np.sum(
            reserves[opponent] * reserve_weights
        )

        score += 0.5 * (my_reserve - opp_reserve)

        return float(score)