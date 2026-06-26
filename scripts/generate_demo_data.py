"""
Tạo dữ liệu demo CSV.

Mục tiêu:
- Không cần MongoDB ở bước đầu.
- Tạo sẵn data/demo_data1.csv và data/demo_data2.csv.
- Mỗi file có cột order_no và data1 đúng format API/search cần.
"""

import os
import random
from pathlib import Path

import pandas as pd


DATA_DIR = Path("workspace/data") if Path("workspace").exists() else Path("data")


def make_data1_text(i: int) -> str:
    """
    Tạo chuỗi data1 giả lập cho nhóm feature giao dịch/rút tiền.

    i:
        Số thứ tự record.

    Return:
        String data1 đã merge nhiều feature bằng dấu phẩy, tương tự logic `_merge_cols_to_data1`.
    """
    bank = random.choice(["bank=A", "bank=B", "bank=C", "bank=D"])
    amount = random.choice([100000, 300000, 1000000, 3000000, 9000000, 15000000])
    is_valid_font = random.choice([0, 1])
    crypto_address_count = random.choice([0, 0, 1, 2, 3, 5])
    total_bet_amount = random.choice([0, 50000, 100000, 500000, 2000000])
    device_deposit_times = random.choice([0, 1, 2, 5, 10])
    fake_ratio = random.choice([0.0, 0.1, 0.25, 0.5, 0.9])
    hour = random.choice([1, 2, 3, 10, 14, 21, 23])

    return (
        f"{bank},amount={amount},is_valid_font={is_valid_font},"
        f"crypto_address_count={crypto_address_count},total_bet_amount={total_bet_amount},"
        f"device_deposit_times={device_deposit_times},fake_ratio={fake_ratio},hour={hour},row={i}"
    )


def make_data2_text(i: int) -> str:
    """
    Tạo chuỗi data1 giả lập cho nhóm feature device/IP/velocity.

    Trong API vẫn dùng field `data1`, nhưng endpoint `/search/data2` sẽ search trên index data2.
    """
    device = random.choice(["device=ios", "device=android", "device=web", "device=unknown"])
    ip_risk = random.choice(["ip_risk=low", "ip_risk=medium", "ip_risk=high"])
    withdraw_count_1h = random.choice([0, 1, 2, 5, 10, 20])
    amount_ratio = random.choice([0.5, 1.0, 1.5, 2.0, 4.2, 8.0])
    blacklist_hit = random.choice([0, 0, 0, 1])
    account_age_days = random.choice([1, 3, 7, 30, 180, 365])

    return (
        f"{device},{ip_risk},withdraw_count_1h={withdraw_count_1h},"
        f"amount_ratio={amount_ratio},blacklist_hit={blacklist_hit},"
        f"account_age_days={account_age_days},row={i}"
    )


def generate_csv(path: Path, maker, n_rows: int) -> None:
    """
    Sinh CSV demo.

    path:
        File output.

    maker:
        Hàm tạo chuỗi data1 theo index i.

    n_rows:
        Số dòng cần tạo.
    """
    rows = []
    for i in range(n_rows):
        rows.append(
            {
                "order_no": f"DEMO{i:06d}",
                "data1": maker(i),
                "label": random.choice([0, 0, 0, 1]),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved {n_rows} rows to {path}")


def main() -> None:
    """Entry point."""
    random.seed(42)
    generate_csv(DATA_DIR / "demo_data1.csv", make_data1_text, n_rows=1000)
    generate_csv(DATA_DIR / "demo_data2.csv", make_data2_text, n_rows=1000)


if __name__ == "__main__":
    main()
