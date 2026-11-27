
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

        moves = get_valid_moves(board, reserves, player)
        safe_moves = []
        fallback = random_move(board, reserves, player)

        for move in moves:
            if time.perf_counter() - start >= 1.8:
                return safe_moves[0] if safe_moves else fallback

            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            winner = check_winner(b, player)

            # Take immediate win
            if winner == player:
                return move

            # Avoid uncovering opponent's win
            if winner == opponent:
                continue

            fallback = move
            opponent_moves = get_valid_moves(b, r, opponent)
            opponent_can_win = False

            for opp_move in opponent_moves:
                if time.perf_counter() - start >= 1.8:
                    return safe_moves[0] if safe_moves else fallback

                b2, r2 = copy_state(b, r)
                execute_move(b2, r2, opponent, opp_move)

                if check_winner(b2, opponent) == opponent:
                    opponent_can_win = True
                    break

            # Keep moves that prevent immediate loss
            if not opponent_can_win:
                safe_moves.append(move)

        if safe_moves:
            return safe_moves[0]

        return fallback
