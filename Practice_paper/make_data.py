import numpy as np
import pandas as pd


def make_stockyard(m, n):       # m: depth of the storage yard, n: width of the storage yard
    stockyard = np.zeros((m, n))
    return stockyard


def make_block(m, n, min_workload_capacity, max_workload_capacity, test_period, stay_min, stay_max):
    col = ['Block', 'Inbound time', 'Outbound time']

    df_block = []

    block_idx = 0
    available_area_min = m * n * min_workload_capacity
    available_area_max = m * n * max_workload_capacity

    live_out_times = []        # 블록의 출고 시간 저장

    for t in range(0, test_period):
        live_out_times = [F for F in live_out_times if F != t]
        I_t = len(live_out_times)       # 현재 재고
        diff_min = max(0, available_area_min - I_t)
        diff_max = max(0, available_area_max - I_t)

        if diff_min > diff_max:  # 범위가 없음
            A_t = 0
        else:
            A_t = np.random.randint(int(diff_min), int(diff_max) + 1)

        inbound_time = t

        for _ in range(A_t):
            duration = np.random.randint(low=stay_min, high=stay_max+1)
            outbound_time = inbound_time + duration

            df_block.append([block_idx, inbound_time, outbound_time])

            # ✅ 수정: outbound_time > t일 때만 추가 (체류 1일 이상)
            if outbound_time > t:
                live_out_times.append(outbound_time)

            block_idx += 1

    df_block = pd.DataFrame(df_block, columns=col)
    return df_block


def check_eligibility(df_block, m, n, min_workload_capacity, max_workload_capacity, test_period):
    blocks = np.zeros(test_period)
    available_area_min = m * n * min_workload_capacity
    available_area_max = m * n * max_workload_capacity

    for i, row in df_block.iterrows():
        inbound_time = row['Inbound time']
        outbound_time = row['Outbound time']

        end_slice = min(outbound_time, test_period)
        blocks[inbound_time:end_slice] += 1

    valid = np.all((blocks >= available_area_min) & (blocks <= available_area_max))

    return valid, blocks





if __name__ == '__main__':
    # stockyard = make_stockyard(4, 5)
    # print(stockyard)

    df_block = make_block(4, 5, 0.7, 0.8, 10, 1, 5)
    eligibility, blocks = check_eligibility(df_block, 4, 5, 0.7, 0.8, 10)
    print(eligibility)
    print(blocks)