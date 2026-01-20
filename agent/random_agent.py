import random

class RandomAgent:
    def select_action(self, env):
        legal_moves = list(env.board.legal_moves)
        move = random.choice(legal_moves)
        return env.action_space.index(move)
