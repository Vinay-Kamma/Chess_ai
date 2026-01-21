import torch
from env.chess_env import ChessEnv
from agent.actor_critic_net import ActorCriticNet
from agent.eval_actor_critic_agent import EvalActorCritic
from agent.random_agent import RandomAgent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def play_one_game(net, verbose=True):
    env = ChessEnv()
    eval_agent = EvalActorCritic(net)
    random_agent = RandomAgent()

    state = env.reset()
    done = False

    move_count = 0

    while not done:
        # ----- Model (White) -----
        state_tensor = (
            torch.tensor(state, dtype=torch.float32)
            .unsqueeze(0)
            .to(device)
        )
        legal_mask = (
            torch.tensor(env.get_legal_action_mask(), dtype=torch.float32)
            .unsqueeze(0)
            .to(device)
        )

        action_idx = eval_agent.select_action(state_tensor, legal_mask)
        state, reward, done = env.step(action_idx)
        move_count += 1

        if done:
            break

        # ----- Random opponent (Black) -----
        rand_action = random_agent.select_action(env)
        state, reward, done = env.step(rand_action)
        move_count += 1

    if verbose:
        print(env.board)
        print("Result:", env.board.result())
        print("Moves:", move_count)
        print("-" * 40)

    return env.board.result(), move_count


if __name__ == "__main__":
    action_size = len(ChessEnv().action_space)

    net = ActorCriticNet(action_size).to(device)
    net.load_state_dict(
        torch.load("checkpoints/actor_critic_ep600.pth", map_location=device)
    )

    net.eval()

    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    moves = []

    NUM_GAMES = 10

    for i in range(NUM_GAMES):
        result, m = play_one_game(net, verbose=True)
        results[result] += 1
        moves.append(m)

    print("\n=== SUMMARY ===")
    print("Wins (model):", results["1-0"])
    print("Losses:", results["0-1"])
    print("Draws:", results["1/2-1/2"])
    print("Avg moves:", sum(moves) / len(moves))
