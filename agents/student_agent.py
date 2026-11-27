"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        deadline = start + 1.8

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        best_move = moves[0]
        best_score = float("-inf")

        alpha = float("-inf")
        beta = float("inf")

        depth = 2

        for move in moves:
            if time.perf_counter() >= deadline:
                break

            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)

            try:
                score = self.minimax(
                    b, r, depth - 1,
                    opponent, player,
                    alpha, beta, deadline
                )
            except TimeoutError:
                break

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, best_score)

            if score == 100000:
                return best_move

        return best_move

    def minimax(self, board, reserves, depth,
                current_player, player,
                alpha, beta, deadline):

        if time.perf_counter() >= deadline:
            raise TimeoutError

        opponent = 3 - player
        last_mover = 3 - current_player
        winner = check_winner(board, last_mover)

        if winner == player:
            return 100000

        if winner == opponent:
            return -100000

        moves = get_valid_moves(
            board, reserves, current_player
        )

        if not moves:
            if current_player == player:
                return -100000
            return 100000

        if depth == 0:
            return self.evaluate(board, player)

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
                alpha = max(alpha, best_score)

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
                beta = min(beta, best_score)

                if alpha >= beta:
                    break

            return best_score

    def evaluate(self, board, player):
        owners, sizes = top_view(board)
        opponent = 3 - player

        my_score = np.sum(
            (sizes + 1)[owners == player]
        )

        opponent_score = np.sum(
            (sizes + 1)[owners == opponent]
        )

        return int(my_score - opponent_score)