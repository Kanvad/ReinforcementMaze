import asyncio
import platform
import numpy as np
import pygame
import random
import sys
import matplotlib.pyplot as plt

# Khởi tạo Pygame
pygame.init()

# Cấu hình mê cung
grid_size = 8  # Kích thước lưới (có thể thay đổi)
num_obstacles = 8  # Số vật cản (có thể thay đổi)
start_pos = (0, 0)  # Điểm bắt đầu (chọn trước)
goal_pos = (5, 5)   # Điểm đích (chọn trước)
cell_size = 80  # Kích thước ô trong Pygame
width, height = grid_size * cell_size, grid_size * cell_size
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Maze Q-Learning with Rewards and Path")

# Màu sắc
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)

# Tạo mê cung với vật cản ngẫu nhiên
def create_maze(grid_size, num_obstacles, start_pos, goal_pos):
    if not (0 <= start_pos[0] < grid_size and 0 <= start_pos[1] < grid_size and
            0 <= goal_pos[0] < grid_size and 0 <= goal_pos[1] < grid_size):
        raise ValueError("Start or goal position is outside the grid!")
    if num_obstacles > grid_size * grid_size - 2:
        raise ValueError("Too many obstacles for the grid size!")
    
    maze = np.zeros((grid_size, grid_size))
    obstacle_count = 0
    while obstacle_count < num_obstacles:
        x, y = random.randint(0, grid_size-1), random.randint(0, grid_size-1)
        if maze[x, y] == 0 and (x, y) != start_pos and (x, y) != goal_pos:
            maze[x, y] = 1
            obstacle_count += 1
    return maze

maze = create_maze(grid_size, num_obstacles, start_pos, goal_pos)

# Tham số Q-Learning
q_table = np.zeros((grid_size * grid_size, 4))  # Số trạng thái = grid_size * grid_size, 4 hành động
alpha = 0.1  # Learning rate
gamma = 0.9  # Discount factor
epsilon = 0.1  # Exploration rate
FPS = 60
episodes = 100
rewards = []  # Lưu phần thưởng mỗi episode

# Hàm vẽ mê cung
def draw_maze(agent_pos, episode):
    screen.fill(WHITE)
    for i in range(grid_size):
        for j in range(grid_size):
            x, y = j * cell_size, i * cell_size
            if maze[i, j] == 1:
                pygame.draw.rect(screen, BLACK, (x, y, cell_size, cell_size))
            elif (i, j) == goal_pos:
                pygame.draw.rect(screen, GREEN, (x, y, cell_size, cell_size))
            elif (i, j) == agent_pos:
                pygame.draw.rect(screen, RED, (x, y, cell_size, cell_size))
            else:
                pygame.draw.rect(screen, WHITE, (x, y, cell_size, cell_size))
            pygame.draw.rect(screen, BLACK, (x, y, cell_size, cell_size), 1)
    # Hiển thị số episode
    font = pygame.font.SysFont(None, 24)
    text = font.render(f"Episode: {episode}", True, BLACK)
    screen.blit(text, (10, 10))
    pygame.display.flip()

# Hàm chuyển tọa độ thành trạng thái
def get_state(pos):
    return pos[0] * grid_size + pos[1]

# Hàm chọn hành động
def choose_action(state):
    if np.random.uniform(0, 1) < epsilon:
        return np.random.randint(0, 4)  # Khám phá
    return np.argmax(q_table[state])  # Khai thác

# Hàm thực hiện hành động
def take_action(pos, action):
    x, y = pos
    if action == 0:  # Lên
        new_pos = (x-1, y)
    elif action == 1:  # Xuống
        new_pos = (x+1, y)
    elif action == 2:  # Trái
        new_pos = (x, y-1)
    else:  # Phải
        new_pos = (x, y+1)

    # Kiểm tra hợp lệ
    if (0 <= new_pos[0] < grid_size and 0 <= new_pos[1] < grid_size and maze[new_pos] != 1):
        reward = 100 if new_pos == goal_pos else -1
        return new_pos, reward, new_pos == goal_pos
    else:
        return pos, -10, False  # Đâm vào tường hoặc ra ngoài lưới

# Hàm vẽ biểu đồ phần thưởng
def plot_rewards():
    plt.plot(range(1, len(rewards) + 1), rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Q-Learning Reward per Episode")
    plt.grid(True)
    plt.show()

# Hàm xuất đường đi tối ưu
def get_optimal_path():
    path = [start_pos]
    agent_pos = start_pos
    state = get_state(agent_pos)
    done = False
    while not done:
        action = np.argmax(q_table[state])
        agent_pos, reward, done = take_action(agent_pos, action)
        path.append(agent_pos)
        state = get_state(agent_pos)
        if len(path) > grid_size * grid_size:  # Ngăn vòng lặp vô hạn
            break
    return path

async def main():
    # Khởi tạo agent
    agent_pos = start_pos

    # Huấn luyện
    for episode in range(episodes):
        agent_pos = start_pos
        state = get_state(agent_pos)
        done = False
        episode_reward = -1  # Khởi tạo phần thưởng
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            action = choose_action(state)
            next_pos, reward, done = take_action(agent_pos, action)
            next_state = get_state(next_pos)
            q_table[state, action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state, action])
            agent_pos = next_pos
            state = next_state
            episode_reward += reward
            draw_maze(agent_pos, episode)
            await asyncio.sleep(1.0 / FPS)
        rewards.append(episode_reward)

    # Kiểm tra sau huấn luyện
    agent_pos = start_pos
    state = get_state(agent_pos)
    done = False
    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        action = np.argmax(q_table[state])
        agent_pos, reward, done = take_action(agent_pos, action)
        state = get_state(agent_pos)
        draw_maze(agent_pos, episodes)
        await asyncio.sleep(1.0 / FPS)

    # Xuất đường đi tối ưu
    optimal_path = get_optimal_path()
    print("Optimal Path:", optimal_path)

    # Vẽ biểu đồ phần thưởng
    plot_rewards()

if platform.system() == "Emscripten":
    asyncio.ensure_future(main())
else:
    if __name__ == "__main__":
        asyncio.run(main())