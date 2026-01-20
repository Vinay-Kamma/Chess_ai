import chess
import numpy as np


PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

class ChessEnv:
    def __init__(self):
        self.board = chess.Board()
        self.action_space = self._build_action_space()

    def reset(self):
        self.board.reset()
        self.position_counts = {}  # for repetition
        self._update_position_count()
        return self._get_state()
    
    def _update_position_count(self):
        fen = self.board.fen()
        self.position_counts[fen] = self.position_counts.get(fen, 0) + 1

    def step(self, action_idx):
        move = self.action_space[action_idx]

        # Final safety check
        if move not in self.board.legal_moves:
            raise ValueError("Illegal move selected")

        # Living cost
        reward = -0.001

        # --- Push the move FIRST ---
        self.board.push(move)

        # Capture reward (now safe)
        if self.board.is_capture(move):
            captured_square = move.to_square
            captured_piece = self.board.piece_at(captured_square)
            if captured_piece:
                pv = PIECE_VALUE.get(captured_piece.piece_type, 0)
                reward += 0.01 * pv

        # Check reward
        if self.board.is_check():
            reward += 0.02

        # Repetition penalty
        self._update_position_count()
        if self.position_counts[self.board.fen()] >= 2:
            reward -= 0.02

        # Terminal reward
        done = self.board.is_game_over()
        if done:
            result = self.board.result()
            if result == "1-0":
                reward += 1.0
            elif result == "0-1":
                reward -= 1.0

        return self._get_state(), reward, done


    def _get_reward(self):
        result = self.board.result()
        if result == "1-0":
            return 1
        elif result == "0-1":
            return -1
        else:
            return 0

    def _get_state(self):
        state = np.zeros((12, 8, 8), dtype=np.float32)

        piece_map = self.board.piece_map()
        for square, piece in piece_map.items():
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
            idx = self._piece_to_plane(piece)
            state[idx, row, col] = 1

        return state

    def _piece_to_plane(self, piece):
        offset = 0 if piece.color == chess.WHITE else 6
        return offset + {
            chess.PAWN: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5,
        }[piece.piece_type]

    def _build_action_space(self):
        actions = []
        for from_sq in chess.SQUARES:
            for to_sq in chess.SQUARES:
                actions.append(chess.Move(from_sq, to_sq))

                for promo in [chess.QUEEN,chess.ROOK, chess.BISHOP, chess.KNIGHT]:
                    actions.append(chess.Move(from_sq,to_sq,promotion=promo))
        return actions
    
    def get_legal_action_mask(self):
        mask= np.zeros(len(self.action_space),dtype=np.float32)

        for move in self.board.legal_moves:
            idx = self.action_space.index(move)
            mask[idx]=1.0

        return mask

