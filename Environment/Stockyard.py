import numpy as np
import gym
from gym import spaces
import pygame
import os

class Stockyard(gym.Env):
    metadata = {'render.modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self,
                 grid_row=5,      # 적치장 행
                 grid_col=6,
                 occupancy_rate=0.3):       # 점유율
        self.grid_row = grid_row
        self.grid_col = grid_col

        self.occupancy_rate = occupancy_rate


        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_row, self.grid_col),
                                            dtype=np.float32)

        self.action_space = spaces.Discrete(4)
        self.action_direction = {
            0: np.array([0, 1]),        # 상
            1: np.array([0, -1]),       # 하
            2: np.array([-1, 0]),       # 좌
            3: np.array([1, 0]),        # 우
        }

        # pygame 렌더링
        self.window = None
        self.window_size = 512      # pygame 윈도우 사이즈
        self.clock = None


    def reset(self, seed=None, return_info=False, options=None):
        super().reset(seed=seed)

        self.grid_row = self.np_random.integers(low=5, high=8)
        self.grid_col = self.np_random.integers(low=5, high=8)

        # --- 2. 장애물 (Obstacles) 설정 ---
        if self.occupancy_rate:
            max_area = round(self.grid_row * self.grid_col * self.occupancy_rate)  # 전체 최대 면적
            while True:
                # --- 1. 목표 블록 (Target Block) 설정 ---
                target_block_row2 = self.np_random.integers(low=0, high=self.grid_row)
                target_block_col2 = self.np_random.integers(low=0, high=self.grid_col)
                target_block_row1 = self.np_random.integers(low=0, high=target_block_row2 + 1)
                target_block_col1 = self.np_random.integers(low=0, high=target_block_col2 + 1)

                length = np.abs(target_block_col2 - target_block_col1 + 1)
                breadth = np.abs(target_block_row2 - target_block_row1 + 1)

                area = length * breadth

                if area <= max_area:
                    break

            self.target_block = {
                'row1': target_block_row1,
                'col1': target_block_col1,
                'row2': target_block_row2,
                'col2': target_block_col2,
            }

            target_block_length = np.abs(self.target_block['col2'] - self.target_block['col1'] + 1)
            target_block_breadth = np.abs(self.target_block['row2'] - self.target_block['row1'] + 1)
            target_block_area = target_block_length * target_block_breadth

            remain_area = max_area - target_block_area  # 채워 넣어야 하는 넓이

            self.obstacles = []
            obstacle_area_sum = 0

            while obstacle_area_sum < remain_area:
                while True:
                    # 2-1. 새로운 장애물 블록의 경계 무작위 생성
                    obstacle_row2 = self.np_random.integers(low=0, high=self.grid_row)
                    obstacle_col2 = self.np_random.integers(low=0, high=self.grid_col)
                    obstacle_row1 = self.np_random.integers(low=0, high=obstacle_row2 + 1)
                    obstacle_col1 = self.np_random.integers(low=0, high=obstacle_col2 + 1)

                    new_obstacle = {
                        'row1': obstacle_row1,
                        'col1': obstacle_col1,
                        'row2': obstacle_row2,
                        'col2': obstacle_col2,
                    }

                    # 2-2. 겹침 검사 함수
                    def check_overlap(block1, block2):
                        # 두 블록이 겹치는 조건 (가장 엄격한 겹침 판정)
                        is_overlap = (block1['col2'] >= block2['col1'] and
                                      block1['col1'] <= block2['col2'] and
                                      block1['row2'] >= block2['row1'] and
                                      block1['row1'] <= block2['row2'])
                        return is_overlap

                    # 2-3. 목표 블록과의 겹침 검사
                    is_overlapping_target = check_overlap(new_obstacle, self.target_block)

                    # 2-4. 기존 장애물들과의 겹침 검사
                    is_overlapping_existing_obstacle = False
                    for existing_obstacle in self.obstacles:
                        if check_overlap(new_obstacle, existing_obstacle):
                            is_overlapping_existing_obstacle = True
                            break  # 하나라도 겹치면 바로 루프 탈출

                    # 2-5. 겹치지 않는다면 (AND 조건 만족) 루프 탈출
                    if not is_overlapping_target and not is_overlapping_existing_obstacle:
                        break

                # 2-6. 새로운 장애물 확정 및 리스트에 추가
                obstacle = new_obstacle

                obstacle_length = np.abs(obstacle['col2'] - obstacle['col1'] + 1)
                obstacle_breadth = np.abs(obstacle['row2'] - obstacle['row1'] + 1)
                obstacle_area = obstacle_length * obstacle_breadth
                # obstacle_area_sum += obstacle_area
                # self.obstacles.append(obstacle)

                # 최대 면적을 초과할 경우를 대비하여 여기서 면적 검사
                if (obstacle_area_sum + obstacle_area + target_block_area) <= max_area:
                    obstacle_area_sum += obstacle_area
                    self.obstacles.append(obstacle)
                # else: (최대 면적을 초과하면 해당 블록은 추가하지 않고 다시 시도)


        observation = self._get_obs()

        return observation


    def _get_obs(self):
        observation = np.zeros(shape=(2, self.grid_row, self.grid_col),
                                            dtype=np.float32)
        observation[0, self.target_block['row1']:self.target_block['row2'] + 1, self.target_block['col1']:self.target_block['col2'] + 1] = 1
        for obstacle in self.obstacles:
            observation[1, obstacle['row1']:obstacle['row2'] + 1, obstacle['col1']:obstacle['col2'] + 1] = 1

        return observation


    def render(self, mode='human', running = True):
        if self.window is None and mode == 'human':
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and mode == 'human':
            self.clock = pygame.time.Clock()

        self.canvas = pygame.Surface((self.window_size, self.window_size))
        self.canvas.fill((255, 255, 255))
        # [수정] 가장 큰 차원에 1칸 (출구)을 더한 크기로 픽셀 크기 계산
        max_dim = max(self.grid_row, self.grid_col + 1)  # 출구 1칸을 col에 포함
        pix_square_size = self.window_size / max_dim

        entrance_color = (251, 229, 214)
        target_block_color = (255, 192, 0)
        obstacle_color = (118, 113, 113)

        borderradius = 18

        # 1. 장애물 (Obstacles) 그리기 (이 부분이 추가되어야 블록이 먼저 그려짐)
        for obstacle in self.obstacles:
            pygame.draw.rect(
                self.canvas,
                obstacle_color,
                pygame.Rect(
                    pix_square_size * obstacle['col1'],
                    pix_square_size * obstacle['row1'],
                    pix_square_size * (obstacle['col2'] - obstacle['col1'] + 1),
                    pix_square_size * (obstacle['row2'] - obstacle['row1'] + 1)
                ),
                border_radius=borderradius
            )

        # 2. 목표 블록 (Target Block) 그리기
        pygame.draw.rect(
            self.canvas,
            target_block_color,
            pygame.Rect(
                pix_square_size * self.target_block['col1'],
                pix_square_size * self.target_block['row1'],
                pix_square_size * (self.target_block['col2'] - self.target_block['col1'] + 1),
                pix_square_size * (self.target_block['row2'] - self.target_block['row1'] + 1)
            ),
            border_radius=borderradius
        )

        # 3. 출구 (Exit) 그리기 (위치 및 크기 유지)
        # X 시작점: grid_col 칸의 끝 (즉, grid_col * pix_square_size)
        pygame.draw.rect(
            self.canvas,
            entrance_color,
            pygame.Rect(
                pix_square_size * self.grid_col,  # 시작 X
                0,
                pix_square_size,  # 너비 (1칸)
                pix_square_size * self.grid_row  # 높이 (grid_row 칸)
            )
        )

        # 4. 격자 선 그리기 (가시성 향상을 위해 추가)
        for x in range(self.grid_col + 2):  # 격자 + 출구 선까지 그리기 위해 +2
            if x == 0:
                pygame.draw.line(
                    self.canvas,
                    (0, 0, 0),
                    (pix_square_size * x, 0),
                    (pix_square_size * x, pix_square_size * self.grid_row),
                    width=5,
                )
            else:
                pygame.draw.line(
                    self.canvas,
                    (0, 0, 0),
                    (pix_square_size * x, 0),
                    (pix_square_size * x, pix_square_size * self.grid_row),
                    width=1,
                )
        for y in range(self.grid_row + 1):
            if y == 0 or y == self.grid_row:
                pygame.draw.line(
                    self.canvas,
                    (0, 0, 0),
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=5,
                )

            else:
                pygame.draw.line(
                    self.canvas,
                    (0, 0, 0),
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=1,
                )

        if mode == 'human':
            while running:
                self.window.blit(self.canvas, self.canvas.get_rect())
                pygame.event.pump()
                pygame.display.update()

                self.clock.tick(self.metadata['render_fps'])

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False



    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()



if __name__ == '__main__':
    # stockyard = Stockyard()
    # for i in range(5):
    #     stockyard.reset()
    #     print(f'Stockyard: {stockyard.grid_row}x{stockyard.grid_col}')
    #     print('Obstacles: \n\t', stockyard.obstacles)
    #     print('Target block:', stockyard.target_block)
    #     print()
    #     stockyard.render()
        # pygame.image.save(stockyard.canvas, f'stockyard_example1-{i}.png')
    output_dir = '../Stockyard_example'
    os.makedirs(output_dir, exist_ok=True)
    for occupancy in [0.3, 0.5, 0.7]:
        stockyard = Stockyard(occupancy_rate=occupancy)
        for i in range(5):
            stockyard.reset()
            print(f'Stockyard: {stockyard.grid_row}x{stockyard.grid_col}')
            print('Obstacles: \n\t', stockyard.obstacles)
            print('Target block:', stockyard.target_block)
            print()
            stockyard.render()
            image_name = f'stockyard_example_{occupancy * 100}%-{i}.png'
            output_path = os.path.join(output_dir, image_name)
            pygame.image.save(stockyard.canvas, output_path)
