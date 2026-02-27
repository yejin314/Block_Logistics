import numpy as np
import pandas as pd

from make_data import *

from ortools.linear_solver import pywraplp
import matplotlib.pyplot as plt

import os

def build_pslap_mathematical(m, n, min_workload_capacity, max_workload_capacity, test_period, stay_min, stay_max):
    # 데이터 생성
    df_block = make_block(m, n, min_workload_capacity, max_workload_capacity, test_period, stay_min, stay_max)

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

    S = {}
    F = {}

    for i in I:
        S[i] = int(df_block[df_block['Block'] == i]['Inbound time'].iloc[0])
        F[i] = int(df_block[df_block['Block'] == i]['Outbound time'].iloc[0])

    for j in range(m * n):
        col = j // m
        row = j % m
        J[j] = (row, col)

    path_dict = {j:access_path(j, m) for j in range(len(J))}

    INF = solver.infinity()

    # 결정변수 정의
    X = {}      # 블록 i가 적치 위치 j에 시점 t에 들어왔는지
    Y = {}      # 적치 위치 j에 시점 t에 블록이 존재하는지

    for t in T:
        for i in I:
            for j in range(len(J)):
                    X[i, j, t] = solver.BoolVar(f'X_{i}_{j}_{t}')

    for j in range(len(J)):
        for t in T:
            Y[j, t] = solver.BoolVar(f'Y_{j}_{t}')


    # 제약 조건
    # Eq(2): 각 입고 블록은 한 지점에만 적치
    for t in T:
        for i in IO[t]:
            ct_2 = solver.Constraint(1, 1)
            for j in range(len(J)):
                ct_2.SetCoefficient(X[i, j, t], 1)

    # Eq(3): 한 위치에는 동시에 한 블록만 적치
    for t in T:
        for j in range(len(J)):
            ct_3 = solver.Constraint(0, 1)
            for i in IO[t]:
                ct_3.SetCoefficient(X[i, j, t], 1)

    # Eq(4): 빈 공간에만 블록 적치 가능
    for t in T:
        for i in IO[t]:
            S_i = S[i]
            for j in range(len(J)):
                ct_4 = solver.Constraint(-INF, 1)
                ct_4.SetCoefficient(X[i, j, S_i], 1)
                ct_4.SetCoefficient(Y[j, S_i], 1)

    # Eq(5): 체류 기간 제약
    for i in I:
        S_i = S[i]
        F_i = F[i]
        for j in range(len(J)):
            end_time = min(F_i, test_period)
            for storage_time in range(S_i + 1, end_time):
                ct_5 = solver.Constraint(0, INF)
                ct_5.SetCoefficient(Y[j, storage_time], 1)
                ct_5.SetCoefficient(X[i, j, S_i], -1)

    # Eq(6): 출고 시점 위치=입고 시점 위치
    for i in I:
        S_i = S[i]
        F_i = F[i]
        if F_i < test_period:
            for j in range(len(J)):
                ct_6 = solver.Constraint(0, 0)
                ct_6.SetCoefficient(X[i, j, S_i], -1)
                ct_6.SetCoefficient(X[i, j, F_i], 1)

    # 목적함수
    Z = {}
    for t in T:
        for j in range(len(J)):
            for k in path_dict[j]:
                for i in I:
                    z = solver.BoolVar(f'Z_{i}_{j}_{k}_{t}')
                    Z[i, j, k, t] = z

                    # z <= X[i,j,t]
                    ct1 = solver.Constraint(-INF, 0)
                    ct1.SetCoefficient(z, 1)
                    ct1.SetCoefficient(X[i, j, t], -1)

                    # z <= Y[k,t]
                    ct2 = solver.Constraint(-INF, 0)
                    ct2.SetCoefficient(z, 1)
                    ct2.SetCoefficient(Y[k, t], -1)

                    # z >= X + Y - 1  → X + Y - z <= 1
                    ct3 = solver.Constraint(-INF, 1)
                    ct3.SetCoefficient(X[i, j, t], 1)
                    ct3.SetCoefficient(Y[k, t], 1)
                    ct3.SetCoefficient(z, -1)

    objective = solver.Objective()

    for t in T:
        # 입고 시 장애 블록
        for i in IO[t]:
            for j in range(len(J)):
                for k in path_dict[j]:
                    objective.SetCoefficient(Z[i, j, k, t], 1)

        # 출고 시 장애 블록
        for i in OO[t]:
            for j in range(len(J)):
                for k in path_dict[j]:
                    objective.SetCoefficient(Z[i, j, k, t], 1)

    objective.SetMinimization()

    # 풀기
    status = solver.Solve()

    if status == pywraplp.Solver.OPTIMAL:
        print('Optimal objective value:', solver.Objective().Value())
    else:
        print('Status:', status)

    assign = []
    for i in I:
        S_i = S[i]  # 블록 i의 입고 시점
        F_i = F[i]  # 블록 i의 출고 시점
        for j in range(len(J)):
            # 입고 시점에 어디 배정되었는지만 확인하면 됨!
            if X[i, j, S_i].solution_value() > 0.5:
                # (블록번호, 위치, 입고시간, 출고시간) 저장
                assign.append((i, j, S_i, F_i))

    return assign, df_block


def access_path(j, m):

    col = j // m
    row = j % m

    # 맨 마지막 행이 출구
    path = []
    for r in range(row+1, m):   # j 뒤쪽 셀들
        jj = col*m + r
        path.append(jj)
    return path


def assign_stockyard(assign_result, m, n, t):
    J = {}  # 위치 좌표 인덱스
    for j in range(m * n):
        col = j // m
        row = j % m
        J[j] = (row, col)

    j_list = []
    outbound_times = []

    for result in assign_result:
        j_list.append(result[1])
        outbound_times.append(result[3])

    max_time = max(outbound_times)

    c = range(n)
    r = range(m)

    df_storage = pd.DataFrame(index=r, columns=c)

    for result in assign_result:
        block_id = result[0]
        location_row = J[j_list[block_id]][0]
        location_col = J[j_list[block_id]][1]
        inbound_time = result[2]
        outbound_time = result[3]

        if t in range(inbound_time, outbound_time):
            df_storage.loc[location_row, location_col] = block_id

    return df_storage


def save_assign_result(assign_result, m, n):
    column = ['Block', 'Location_row', 'Location_col', 'Inbound time', 'Outbound time']
    df_result = []

    J = {}  # 위치 좌표 인덱스
    for j in range(m * n):
        col = j // m
        row = j % m
        J[j] = (row, col)

    for result in assign_result:
        block_id = result[0]
        location_row = J[result[1]][0]
        location_col = J[result[1]][1]
        inbound_time = result[2]
        outbound_time = result[3]

        df_result.append([block_id, location_row, location_col, inbound_time, outbound_time])

    df_result = pd.DataFrame(df_result, columns=column)

    return df_result


if __name__ == '__main__':
    m = 5
    n = 10

    block_path = f'blocks_{m}x{n}_1.xlsx'
    result_path = f'blocks_{m}x{n}_1_mip.xlsx'
    storage_path = f'blocks_{m}x{n}_1_storage.xlsx'

    assign, df_block = build_pslap_mathematical(m, n, 0.7, 0.9, 10, 1, 7)

    df_block.to_excel(block_path)

    print("\n--- [ 최적 보관 위치 할당 결과 ] ---")
    for result in assign:
        block_id = result[0]
        loc = result[1]
        in_t = result[2]
        out_t = result[3]
        print(f'Block {block_id:>2} | 위치: {loc} | 체류기간: Time {in_t} ~ {out_t}')

    df_result = save_assign_result(assign, m, n)
    df_result.to_excel(result_path, index=False)

    print()

    with pd.ExcelWriter(storage_path, engine='openpyxl') as writer:
        for t in range(10):
            df_storage = assign_stockyard(assign, m, n, t)
            print(f't = {t}')
            print(df_storage)
            print()
            df_storage.to_excel(writer, sheet_name=f'assignment_{t}')
