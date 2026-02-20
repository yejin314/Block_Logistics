import numpy as np
import pandas as pd

from make_data import *

from ortools.linear_solver import pywraplp

def build_pslap_mathematical(m, n, workload_capacity, test_period, stay_min, stay_max):
    # 데이터 생성
    df_block = make_block(m, n, workload_capacity, test_period, stay_min, stay_max)

    # 솔버 정의
    solver = pywraplp.Solver.CreateSolver('CBC')

    # 인덱스 정의
    I = range(len(df_block))
    J = {}  # 위치 좌표 인덱스
    T = range(test_period)

    IO = {}
    OO = {}
    for t in T:
        IO[t] = list(df_block[df_block['Inbound time'] == t]['Block'])
        OO[t] = list(df_block[df_block['Outbound time'] == t]['Block'])

    for j in range(m * n):
        col = j // m
        row = j % m
        J[j] = (row, col)

    INF = solver.infinity()

    # 결정변수 정의
    X = {}      # 블록 i가 적치 위치 j에 시점 t에 들어왔는지
    Y = {}      # 적치 위치 j에 시점 t에 블록이 존재하는지

    for t in T:
        for i in IO[t]:
            for j in range(len(J)):
                    X[i, j, t] = solver.BoolVar(f'X_{i}_{j}_{t}')

    for j in range(len(J)):
        for t in T:
            Y[j, t] = solver.BoolVar(f'Y_{j}_{t}')


    # 제약 조건
    # Eq(2): 각 입고 블록은 한 지점에만 적치
    for t in T:
        for i in IO[t]:
            ct = solver.Constraint(1, 1)
            for j in range(len(J)):
                ct.SetCoefficient(X[i, j, t], 1)

    # Eq(3): 한 위치에는 동시에 한 블록만 적치
    for t in T:
        for j in range(len(J)):
            ct = solver.Constraint(0, 1)
            for i in IO[t]:
                ct.SetCoefficient(X[i, j, t], 1)




if __name__ == '__main__':
    m = 4
    n = 5

    stockyard = make_stockyard(m, n)
    J = {}      # 위치 좌표 인덱스

    for j in range(m*n):
        col = j // m
        row = j % m
        J[j] = (row, col)

    build_pslap_mathematical(m, n, 0.75, 10, 1, 5)