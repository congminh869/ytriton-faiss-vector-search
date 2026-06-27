"""Test nhanh FastAPI search endpoints."""

import json
import time

import requests


BASE_URL = "http://localhost:8000"


def post_json(path: str, payload: dict) -> None:
    """Gửi POST request và in response."""
    url = BASE_URL + path
    # print(f"POST {url}")
    t_1 = time.time()
    resp = requests.post(url, json=payload, timeout=30)
    t_2 = time.time()-t_1
    print("status:", resp.status_code, t_2)
    # try:
    #     print(json.dumps(resp.json(), ensure_ascii=False, indent=2)[:2000])
    # except Exception:
    #     print(resp.text[:2000])


def main() -> None:
    """Entry point."""
    time.sleep(1)
    print("Health:")
    try:
        print(requests.get(BASE_URL + "/health", timeout=5).json())
    except Exception as exc:
        print("Health failed:", exc)
    while True:
        # post_json(
        #     "/search/data1",
        #     {
        #         "data1": "bank=A,amount=9000000,is_valid_font=0,crypto_address_count=3,total_bet_amount=100000",
        #         "top_k": 5,
        #         "include_text": True,
        #     },
        # )

        # post_json(
        #     "/search/data2",
        #     {
        #         "data1": "device=ios,ip_risk=high,withdraw_count_1h=5,amount_ratio=4.2",
        #         "top_k": 5,
        #         "include_text": True,
        #     },
        # )
        post_json(
            "/search/xxx_user_data_KY",
            {
                "data1": "243060,0,0.0,0.0,3000.0,0,0,0,12773,-1508971622,0.0,1,VIP6,h5,4002,919,true,0.0,0,1000,-93429772,0,0,1,1,0,false,-1439,0,-17321,1,0,0,0,-361,1,0,0,1,1813.135,check_bank,100,1,0,1081,0,1,",
                "top_k": 5,
                "include_text": False,
            },
        )
        # time.sleep(10)
        # break


if __name__ == "__main__":
    main()
