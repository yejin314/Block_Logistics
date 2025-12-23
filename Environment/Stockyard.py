import numpy as np
import gym
from gym import spaces
import pygame
import os
import torch
import imageio


class Stockyard(gym.Env):
    metadata = {'render.modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self,
                 occupancy_rate=0.3):

        self.action_space = spaces.Discrete(4)
        self.action_direction = {
            0: (0, -1),        # 상
            1: (0, 1),       # 하
            2: (-1, 0),       # 좌
            3: (1, 0),        # 우
        }

        self.occupancy_rate = occupancy_rate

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


        self.observation = self._get_obs()

        return self.observation


    def _get_obs(self):

        obs = np.zeros(shape=(2, self.grid_row, self.grid_col),
                                            dtype=np.float32)
        obs[0, self.target_block['row1']:self.target_block['row2'] + 1, self.target_block['col1']:self.target_block['col2'] + 1] = 1
        for obstacle in self.obstacles:
            obs[1, obstacle['row1']:obstacle['row2'] + 1, obstacle['col1']:obstacle['col2'] + 1] = 1

        return obs

    def step(self, action):
        # 1. 이동 방향 설정
        dr, dc = self.action_direction[action]

        reward = -0.1
        done = False

        # 현재 목표 블록 경계
        r1, c1 = self.target_block['row1'], self.target_block['col1']
        r2, c2 = self.target_block['row2'], self.target_block['col2']

        # 다음 위치 계산
        next_r1, next_c1 = r1 + dr, c1 + dc
        next_r2, next_c2 = r2 + dr, c2 + dc

        # 1. 성공 조건 검사: 목표 블록이 출구 열(self.grid_col)에 진입하는 경우
        is_success = (next_c2 == self.grid_col)

        # 2. 벽 충돌 검사: 상, 하, 좌 경계를 벗어나거나 출구를 완전히 넘어선 경우
        is_hit_wall = (
                next_r1 < 0 or
                next_r2 >= self.grid_row or
                next_c1 < 0
        )

        # 3. 장애물 충돌 검사
        can_move = True
        if not is_success and not is_hit_wall:
            # 작업 공간 내에서 이동할 때만 장애물 검사
            current_obs = self._get_obs()
            obstacle_map = current_obs[1]

            if dr > 0:
                if np.any(obstacle_map[next_r2, next_c1:next_c2 + 1]): can_move = False
            elif dr < 0:
                if np.any(obstacle_map[next_r1, next_c1:next_c2 + 1]): can_move = False
            elif dc > 0:
                if np.any(obstacle_map[next_r1:next_r2 + 1, next_c2]): can_move = False
            elif dc < 0:
                if np.any(obstacle_map[next_r1:next_r2 + 1, next_c1]): can_move = False

        # 4. 상태 업데이트
        if is_hit_wall or not can_move:
            # 충돌 발생: 이동하지 않고 벌점 부여
            reward = -1.0

        elif is_success:
            # 성공적으로 출구에 도달
            reward = 10.0
            done = True
            # 목표 블록 위치를 출구로 업데이트
            self.target_block['row1'] = next_r1
            self.target_block['col1'] = next_c1
            self.target_block['row2'] = next_r2
            self.target_block['col2'] = next_c2

        else:
            # 유효한 이동 (작업 공간 내)
            self.target_block['row1'] = next_r1
            self.target_block['col1'] = next_c1
            self.target_block['row2'] = next_r2
            self.target_block['col2'] = next_c2
            # reward = -0.1 유지

        # 5. Observation 갱신 및 반환
        observation = self._get_obs()
        info = {}

        return observation, reward, done, info


    def render(self, mode='human', running = True):
        # [수정] 가장 큰 차원에 1칸 (출구)을 더한 크기로 픽셀 크기 계산
        max_dim = max(self.grid_row, self.grid_col + 1)  # 출구 1칸을 col에 포함
        # pix_square_size = self.window_size / max_dim
        pix_square_size = 60

        # 2. 격자 크기에 따른 실제 필요한 너비와 높이 계산
        # (grid_col + 1은 출구 영역 포함)
        canvas_width = int(pix_square_size * (self.grid_col + 1))
        canvas_height = int(pix_square_size * self.grid_row)

        if mode == 'human':
            if self.window is None:
                pygame.init()

                self.window = pygame.display.set_mode((canvas_width, canvas_height))
            else:
                # [중요] 만약 grid_row/col이 가변적이라면 창 크기를 매번 맞춰줍니다.
                if self.window.get_size() != (canvas_width, canvas_height):
                    self.window = pygame.display.set_mode((canvas_width, canvas_height))


            if self.clock is None:
                self.clock = pygame.time.Clock()

        self.canvas = pygame.Surface((canvas_width, canvas_height))

        self.canvas.fill((255, 255, 255))

        # entrance_color = (251, 229, 214)
        # target_block_color = (255, 192, 0)
        # obstacle_color = (118, 113, 113)

        # 추천 색상
        entrance_color = (229, 232, 232)
        target_block_color = (244, 208, 63)
        obstacle_color = (128, 139, 148)
        line_color = (213, 219, 221)
        wall_color = (44, 62, 80)

        borderradius = 15

        padding = int(pix_square_size * 0.1)

        # 1. 적치장 격자 선 그리기 (가시성 향상을 위해 추가)
        for x in range(self.grid_col + 2):
            if x == 0:
                pygame.draw.line(
                    self.canvas,
                    wall_color,
                    (pix_square_size * x, 0),
                    (pix_square_size * x, pix_square_size * self.grid_row),
                    width=10,
                )
            else:
                pygame.draw.line(
                    self.canvas,
                    line_color,
                    (pix_square_size * x, 0),
                    (pix_square_size * x, pix_square_size * self.grid_row),
                    width=1,
                )
        for y in range(self.grid_row + 1):
            if y == 0 or y == self.grid_row:
                pygame.draw.line(
                    self.canvas,
                    wall_color,
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=10,
                )

            else:
                pygame.draw.line(
                    self.canvas,
                    line_color,
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=1,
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

        # 4. 출구를 위한 격자 그리기
        for y in range(self.grid_row + 1):
            if y == 0 or y == self.grid_row:
                pygame.draw.line(
                    self.canvas,
                    line_color,
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=10,
                )

            else:
                pygame.draw.line(
                    self.canvas,
                    line_color,
                    (0, pix_square_size * y),
                    (pix_square_size * (self.grid_col + 1), pix_square_size * y),  # 출구 너비까지
                    width=1,
                )

        # 1. 장애물 (Obstacles) 그리기 (이 부분이 추가되어야 블록이 먼저 그려짐)
        for obstacle in self.obstacles:
            pygame.draw.rect(
                self.canvas,
                obstacle_color,
                pygame.Rect(
                    pix_square_size * obstacle['col1'] + padding,
                    pix_square_size * obstacle['row1'] + padding,
                    pix_square_size * (obstacle['col2'] - obstacle['col1'] + 1) - 2 * padding,
                    pix_square_size * (obstacle['row2'] - obstacle['row1'] + 1) - 2 * padding
                ),
                border_radius=borderradius
            )

        # 2. 목표 블록 (Target Block) 그리기
        pygame.draw.rect(
            self.canvas,
            target_block_color,
            pygame.Rect(
                pix_square_size * self.target_block['col1'] + padding,
                pix_square_size * self.target_block['row1'] + padding,
                pix_square_size * (self.target_block['col2'] - self.target_block['col1'] + 1) - 2 * padding,
                pix_square_size * (self.target_block['row2'] - self.target_block['row1'] + 1) - 2 * padding
            ),
            border_radius=borderradius
        )

        if mode == 'human':
            self.window.blit(self.canvas, self.canvas.get_rect())
            pygame.display.flip()

            # 창을 닫을 때까지 대기하는 루프
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        # 창 닫기 버튼을 누르면 루프를 종료하고 함수를 빠져나감
                        waiting = False
                self.clock.tick(60)

    def _make_ui(self):
        pass

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()



if __name__ == '__main__':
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
            image_name = f'stockyard_example_4.1-{occupancy * 100}%-{i}.png'
            output_path = os.path.join(output_dir, image_name)
            pygame.image.save(stockyard.canvas, output_path)
