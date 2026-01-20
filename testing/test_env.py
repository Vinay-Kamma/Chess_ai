from env.chess_env import ChessEnv
from agent.random_agent import RandomAgent

env = ChessEnv()
agent = RandomAgent()

state = env.reset()
done = False
move_count = 0

while not done:
    action = agent.select_action(env)
    state, reward, done = env.step(action)
    move_count += 1

print("Game finished in", move_count, "moves")
print("Final reward:", reward)
