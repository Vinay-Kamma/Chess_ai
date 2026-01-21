import pygame
import chess
import torch

from env.chess_env import ChessEnv
from agent.eval_actor_critic_agent import EvalActorCritic
from agent.actor_critic_net import ActorCriticNet

# ---------------- CONFIG ----------------
SQUARE_SIZE = 80
BOARD_SIZE = 8
WINDOW_SIZE = SQUARE_SIZE * BOARD_SIZE

WHITE = (240, 217, 181)
BLACK = (181, 136, 99)
HIGHLIGHT = (186, 202, 68)

# ----------------------------------------

class ChessGUI:
    def __init__(self, mode="pvp", model_path=None, temperature=0.0):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("RL Chess")

        self.env = ChessEnv()
        self.state = self.env.reset()
        self.legal_targets = []

        self.selected_square = None
        self.mode = mode
        self.temperature = temperature

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if mode == "pva":
            action_size = len(self.env.action_space)
            net = ActorCriticNet(action_size).to(self.device)
            net.load_state_dict(torch.load(model_path, map_location=self.device))
            net.eval()
            self.ai = EvalActorCritic(net)
        else:
            self.ai = None

        self.images = self.load_images()

    def load_images(self):
        images = {}
        pieces = ["p", "n", "b", "r", "q", "k"]
        for color in ["w", "b"]:
            for p in pieces:
                key = color + p
                images[key] = pygame.image.load(
                    f"gui/assets/{key}.png"
                )
                images[key] = pygame.transform.scale(
                    images[key], (SQUARE_SIZE, SQUARE_SIZE)
                )
        return images

    def draw_board(self):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                color = WHITE if (row + col) % 2 == 0 else BLACK
                pygame.draw.rect(
                    self.screen,
                    color,
                    pygame.Rect(
                        col * SQUARE_SIZE,
                        row * SQUARE_SIZE,
                        SQUARE_SIZE,
                        SQUARE_SIZE,
                    ),
                )

    def draw_pieces(self):
        board = self.env.board
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                col = chess.square_file(square)
                row = 7 - chess.square_rank(square)
                key = ("w" if piece.color else "b") + piece.symbol().lower()
                self.screen.blit(
                    self.images[key],
                    (col * SQUARE_SIZE, row * SQUARE_SIZE),
                )

    def handle_click(self, pos):
        col = pos[0] // SQUARE_SIZE
        row = pos[1] // SQUARE_SIZE
        square = chess.square(col, 7 - row)

        if self.selected_square is None:
            piece = self.env.board.piece_at(square)
            if piece and piece.color == self.env.board.turn:
                self.selected_square = square
                self.legal_targets = [
                    move.to_square
                    for move in self.env.board.legal_moves
                    if move.from_square == square
                ]
        else:
            move = chess.Move(self.selected_square, square)
            if move in self.env.board.legal_moves:
                idx = self.env.action_space.index(move)
                self.state, _, done = self.env.step(idx)

                self.selected_square = None
                self.legal_targets = []

                if self.mode == "pva" and not done:
                    self.ai_move()
            else:
                self.selected_square = None
                self.legal_targets = []


    def ai_move(self):
        state_tensor = (
            torch.tensor(self.state, dtype=torch.float32)
            .unsqueeze(0)
            .to(self.device)
        )
        mask = torch.tensor(
            self.env.get_legal_action_mask(), dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        action_idx = self.ai.select_action(state_tensor, mask)
        self.state, _, _ = self.env.step(action_idx)

    def draw_highlights(self):
        if self.selected_square is not None:
            col = chess.square_file(self.selected_square)
            row = 7 - chess.square_rank(self.selected_square)
            pygame.draw.rect(
                self.screen,
                HIGHLIGHT,
                pygame.Rect(
                    col * SQUARE_SIZE,
                    row * SQUARE_SIZE,
                    SQUARE_SIZE,
                    SQUARE_SIZE,
                ),
                4,
            )

        for sq in self.legal_targets:
            col = chess.square_file(sq)
            row = 7 - chess.square_rank(sq)
            pygame.draw.circle(
                self.screen,
                (50, 200, 50),
                (
                    col * SQUARE_SIZE + SQUARE_SIZE // 2,
                    row * SQUARE_SIZE + SQUARE_SIZE // 2,
                ),
                10,
            )


    def run(self):
        running = True
        clock = pygame.time.Clock()

        while running:
            clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_click(pygame.mouse.get_pos())
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.state = self.env.reset()
                        self.selected_square = None
                        self.legal_targets = []


            self.draw_board()
            self.draw_pieces()
            self.draw_highlights()
            pygame.display.flip()

        pygame.quit()

if __name__ == "__main__":
    gui = ChessGUI(
    mode="pva",
    model_path="checkpoints/actor_critic_ep800.pth",
    temperature=0.0
)

    gui.run()
