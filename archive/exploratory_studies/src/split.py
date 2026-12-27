import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
for yr in [2024, 2025]:
    for i, chunk in enumerate(pd.read_csv(f"game_tracking_{yr}.csv", chunksize=1_500_000)):
        chunk.to_csv(f"game_tracking_{yr}_part{i+1}.csv", index=False)