import numpy as np
import pandas as pd


def make_stockyard(m, n):       # m: depth of the storage yard, n: width of the storage yard
    stockyard = np.zeros((m, n))
    return stockyard


def make_block(m, n, workload_capacity, test_period, stay_min, stay_max):
    col = ['Block', 'Inbound time', 'Outbound time']

    df_block = []

    block_idx = 0
    available_area = m * n * workload_capacity

    live_out_times = []        # 블록의 출고 시간 저장

    for t in range(0, test_period):
        live_out_times = [F for F in live_out_times if F != t]
        I_t = len(live_out_times)       # 현재 재고
        diff = available_area - I_t

        if diff <= 0:
            A_t = 0
        else:
            A_t = np.random.randint(low=0, high=diff+1)

        inbound_time = t

        for _ in range(A_t):
            duration = np.random.randint(low=stay_min, high=stay_max+1)
            outbound_time = inbound_time + duration

            if outbound_time <= test_period - 1:
                df_block.append([block_idx, inbound_time, outbound_time])
                live_out_times.append(outbound_time)
                block_idx += 1

    df_block = pd.DataFrame(df_block, columns=col)
    return df_block


def check_eligibility(df_block, m, n, workload_capacity):
    start_time = df_block['Inbound time'].min()
    end_time = df_block['Outbound time'].max()

    blocks = np.zeros(end_time - start_time)
    available_area = m * n * workload_capacity

    for i, row in df_block.iterrows():
        blocks[row['Inbound time']:row['Outbound time']] += 1

    if all(blocks) <= available_area:
        return True, blocks
    else:
        return False





if __name__ == '__main__':
    # stockyard = make_stockyard(4, 5)
    # print(stockyard)

    df_block = make_block(3, 5, 0.75, 10, stay_min=1, stay_max=5)
    df_block.to_excel('example_block.xlsx', index=False)
    eligibility, block_array = check_eligibility(df_block, m=3, n=5, workload_capacity=0.75)
    print(eligibility)
    print(block_array)