from datetime import datetime
import json
import traceback

from loguru import logger
import pandas as pd

FORMATS = [
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y.%m.%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%Y-%m-%d",
    "%Y:%m:%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y年%m月%d日 %H:%M:%S",
    "%Y年%m月%d日",
]

def format_time(datetime_str):
    if datetime_str is None:
        return None

    for fmt in FORMATS:
        try:
            return datetime.strptime(datetime_str, fmt)
        except ValueError:
            continue

    return None
    
def date2int(datetime_str):
    dt = format_time(datetime_str)

    if dt is None:
        return None
    if dt.year <= 1970:
        return 0
    return int(dt.timestamp())

def gen_time_diff(end_date, start_date):
    time_diff = None 
    try:
        if end_date not in [None, '', '-'] and start_date not in [None, '', '-']:
            time_diff = date2int(end_date) - date2int(start_date)
    except:
        print(end_date, start_date)
        var = traceback.format_exc()
        logger.error(var)
    return time_diff

def analyze_game_info(game_info):
        """
        Chuẩn hóa tên biến và tính toán các feature từ deposite_game_info
        Bao gồm tính tổng quan và tính theo từng nhóm category
        Trả về dictionary thay vì xử lý DataFrame
        """
        # Default result
        default_result = {
            'total_bet_amount': 0,
            'total_bet_count': 0,
            'total_net_amount': 0,
            'number_game_count': 0,
            'unique_category_count': 0,
            # Feature theo nhóm category
            'sports_bet_amount': 0, 'sports_bet_count': 0, 'sports_net_amount': 0, 'sports_valid_bet_amount': 0, 'sports_game_count': 0,
            'slots_bet_amount': 0, 'slots_bet_count': 0, 'slots_net_amount': 0, 'slots_valid_bet_amount': 0, 'slots_game_count': 0,
            'casino_bet_amount': 0, 'casino_bet_count': 0, 'casino_net_amount': 0, 'casino_valid_bet_amount': 0, 'casino_game_count': 0,
            'cards_bet_amount': 0, 'cards_bet_count': 0, 'cards_net_amount': 0, 'cards_valid_bet_amount': 0, 'cards_game_count': 0,
            'lotto_bet_amount': 0, 'lotto_bet_count': 0, 'lotto_net_amount': 0, 'lotto_valid_bet_amount': 0, 'lotto_game_count': 0,
            'esports_bet_amount': 0, 'esports_bet_count': 0, 'esports_net_amount': 0, 'esports_valid_bet_amount': 0, 'esports_game_count': 0,
        }

        
        
        # Kiểm tra None/NaN trước
        if game_info is None:
            return default_result
        
        if type(game_info) is str and len(game_info)>0:
            game_info = json.loads(game_info)

        try:
            if pd.isna(game_info):
                return default_result
        except (TypeError, ValueError):
            pass
        
        # Kiểm tra list rỗng
        if isinstance(game_info, list) and len(game_info) == 0:
            return default_result
        
        try:
            # Chuẩn hóa thành list
            if isinstance(game_info, dict):
                game_info = [game_info]
            elif not isinstance(game_info, list):
                return default_result
            
            if not game_info:
                return default_result
            
            # Chuẩn hóa tên biến và tổng hợp dữ liệu
            categories = []
            total_bet_amount = 0
            total_bet_count = 0
            total_net_amount = 0
            
            # Khởi tạo biến đếm cho từng nhóm category
            sports_bet_amount = sports_bet_count = sports_net_amount = sports_valid_bet_amount = sports_game_count = 0
            slots_bet_amount = slots_bet_count = slots_net_amount = slots_valid_bet_amount = slots_game_count = 0
            casino_bet_amount = casino_bet_count = casino_net_amount = casino_valid_bet_amount = casino_game_count = 0
            cards_bet_amount = cards_bet_count = cards_net_amount = cards_valid_bet_amount = cards_game_count = 0
            lotto_bet_amount = lotto_bet_count = lotto_net_amount = lotto_valid_bet_amount = lotto_game_count = 0
            esports_bet_amount = esports_bet_count = esports_net_amount = esports_valid_bet_amount = esports_game_count = 0
            
            for info in game_info:
                # Chuẩn hóa tên biến: bet_count/bets_count (định dạng mới từ Kafka có thể dùng bets_count)
                bet_count = info.get('bets_count', info.get('bet_count', 0))
                
                # Chuẩn hóa tên category: category_name/category (định dạng mới ưu tiên category_name)
                category = str(info.get('category_name', info.get('category', 'unknown')))
                
                # Tính tổng các giá trị (xử lý an toàn với None)
                bet_amount = float(info.get('bet_amount', 0) or 0)
                net_amount = float(info.get('net_amount', 0) or 0)
                valid_bet_amount = float(info.get('valid_bet_amount', 0) or 0)
                
                # Cập nhật tổng chung
                total_bet_amount += bet_amount
                total_bet_count += bet_count
                total_net_amount += net_amount
                categories.append(category)
                
                # Phân loại theo nhóm category và cập nhật feature tương ứng
                if '体育' in category or category.endswith('TY'):
                    # Nhóm Sports
                    sports_bet_amount += bet_amount
                    sports_bet_count += bet_count
                    sports_net_amount += net_amount
                    sports_valid_bet_amount += valid_bet_amount
                    sports_game_count += 1
                elif '电子' in category or category.endswith('DZ'):
                    # Nhóm Slots
                    slots_bet_amount += bet_amount
                    slots_bet_count += bet_count
                    slots_net_amount += net_amount
                    slots_valid_bet_amount += valid_bet_amount
                    slots_game_count += 1
                elif '真人' in category or category.endswith('ZR'):
                    # Nhóm Casino
                    casino_bet_amount += bet_amount
                    casino_bet_count += bet_count
                    casino_net_amount += net_amount
                    casino_valid_bet_amount += valid_bet_amount
                    casino_game_count += 1
                elif '棋牌' in category or category.endswith('QP'):
                    # Nhóm Cards
                    cards_bet_amount += bet_amount
                    cards_bet_count += bet_count
                    cards_net_amount += net_amount
                    cards_valid_bet_amount += valid_bet_amount
                    cards_game_count += 1
                elif '彩票' in category or category.endswith('CP'):
                    # Nhóm Lotto
                    lotto_bet_amount += bet_amount
                    lotto_bet_count += bet_count
                    lotto_net_amount += net_amount
                    lotto_valid_bet_amount += valid_bet_amount
                    lotto_game_count += 1
                elif '电竞' in category or category.endswith('DJ'):
                    # Nhóm Esports
                    esports_bet_amount += bet_amount
                    esports_bet_count += bet_count
                    esports_net_amount += net_amount
                    esports_valid_bet_amount += valid_bet_amount
                    esports_game_count += 1
            
            # Tạo dictionary kết quả
            result = {
                'total_bet_amount': total_bet_amount,
                'total_bet_count': total_bet_count,
                'total_net_amount': total_net_amount,
                'number_game_count': len(categories),
                'unique_category_count': len(set(categories)),
                # Thêm feature theo nhóm category
                'sports_bet_amount': sports_bet_amount, 'sports_bet_count': sports_bet_count, 'sports_net_amount': sports_net_amount, 'sports_valid_bet_amount': sports_valid_bet_amount, 'sports_game_count': sports_game_count,
                'slots_bet_amount': slots_bet_amount, 'slots_bet_count': slots_bet_count, 'slots_net_amount': slots_net_amount, 'slots_valid_bet_amount': slots_valid_bet_amount, 'slots_game_count': slots_game_count,
                'casino_bet_amount': casino_bet_amount, 'casino_bet_count': casino_bet_count, 'casino_net_amount': casino_net_amount, 'casino_valid_bet_amount': casino_valid_bet_amount, 'casino_game_count': casino_game_count,
                'cards_bet_amount': cards_bet_amount, 'cards_bet_count': cards_bet_count, 'cards_net_amount': cards_net_amount, 'cards_valid_bet_amount': cards_valid_bet_amount, 'cards_game_count': cards_game_count,
                'lotto_bet_amount': lotto_bet_amount, 'lotto_bet_count': lotto_bet_count, 'lotto_net_amount': lotto_net_amount, 'lotto_valid_bet_amount': lotto_valid_bet_amount, 'lotto_game_count': lotto_game_count,
                'esports_bet_amount': esports_bet_amount, 'esports_bet_count': esports_bet_count, 'esports_net_amount': esports_net_amount, 'esports_valid_bet_amount': esports_valid_bet_amount, 'esports_game_count': esports_game_count,
            }
            
            return result
        except Exception as e:
            logger.info(e)
            return {
                'total_bet_amount': 0,
                'total_bet_count': 0,
                'total_net_amount': 0,
                'number_game_count': 0,
                'unique_category_count': 0,
                # Thêm feature theo nhóm category
                'sports_bet_amount': 0, 'sports_bet_count': 0, 'sports_net_amount': 0, 'sports_valid_bet_amount': 0, 'sports_game_count': 0,
                'slots_bet_amount': 0, 'slots_bet_count': 0, 'slots_net_amount': 0, 'slots_valid_bet_amount': 0, 'slots_game_count': 0,
                'casino_bet_amount': 0, 'casino_bet_count': 0, 'casino_net_amount': 0, 'casino_valid_bet_amount': 0, 'casino_game_count': 0,
                'cards_bet_amount': 0, 'cards_bet_count': 0, 'cards_net_amount': 0, 'cards_valid_bet_amount': 0, 'cards_game_count': 0,
                'lotto_bet_amount': 0, 'lotto_bet_count': 0, 'lotto_net_amount': 0, 'lotto_valid_bet_amount': 0, 'lotto_game_count': 0,
                'esports_bet_amount': 0, 'esports_bet_count': 0, 'esports_net_amount': 0, 'esports_valid_bet_amount': 0, 'esports_game_count': 0,
            }
            
            
data_default ={
        'font_res.is_valid_font_easy_read': None,
        'font_res.font_prob': None,
        'font_res.is_valid_font_margin': None,
        'font_res.font_id': None,
        'check_has_black_border.is_valid_font_easy_read': None,
        'check_has_black_border.has_bottom_black_border': None,
        'check_has_black_border.has_left_black_border': None,
        'check_has_black_border.has_right_black_border': None,
        
        'blurry_result.image_total_check_blurry_result':None,
        'blurry_result.money_area_check_blurry_result':None,
        'blurry_result.money_area_check_blurry_rate':None,
        'blurry_result.image_total_check_blurry_rate':None,
        'blurry_result.name_received_total_check_blurry_result':None,
        'blurry_result.name_received_area_check_blurry_rate':None,
        'blurry_result.header_area_check_blurry_result':None,
        'blurry_result.header_area_check_blurry_rate':None,
        'blurry_result.transaction_status_check_blurry_result':None, 
        'blurry_result.transaction_status_check_blurry_rate':None,
        
        'kie_ser.trans_money': None,
        'order_confirm_time_diff_kie_ser_trans_time': None,
        'kie_ser_trans_time_diff_certificate_edit_time': None,
        
        'crypto_address_count': None,
        
        "total_bet_amount" : None,
        "total_bet_count" : None,
        "total_net_amount" : None,
        "number_game_count" : None,
        'sports_bet_amount': None,
        'sports_bet_count': None,
        'casino_bet_amount': None,
        'casino_bet_count': None,
        "unique_category_count" : None,
        "bet_order_amount_ratio" : None,
        
        'file_name_regex_type': None,
        'file_name_scaled_flag': None,
        
        'certificate_create_time_diff_order_create_time':None,
        'last_deposit_request_at_diff_register_time':None,
        'order_create_time_diff_last_deposit_request_at':None,
        'order_create_time_diff_register_time':None,
        'certificate_edit_time_diff_certificate_create_time':None,
        'order_confirm_time_diff_certificate_edit_time':None,
        # 'order_create_time_diff_earliest_bind_time':None,
        # 'order_create_time_diff_latest_bind_time':None,
        # 'last_deposit_request_at_diff_latest_bind_time':None,
        # 'earliest_bind_time_diff_register_time':None,
        # 'latest_bind_time_diff_register_time':None,
        
        # tự thêm 
        'bank_name_cn':None,
        'bank_name': None,
        "order_status": None,
        'idx_url':None, # thay số bằng chữ
        "credit_rate" : None, # thay số bằng chữ
        "member_grade" : None, # thay số bằng chữ
        "check_camera" : None, # [camera_one, camera_second, camera_third, camera_none]
        
        # "client_version" : "5.3.3",
        # "client_ip" : "36.148.148.100",
        # "client_ip_location" : "湖南省",
    } 

text_value = {
    'idx_url':{"0": "zero",
        "1": "one",
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
        "None": "NONE"},
    "check_camera": {"0":"camera_one", "1":"camera_second", "2":"camera_third", 'None':"camera_none"},
    "member_grade": {
        "VIP0": "vip_zero",
        "VIP1": "vip_one",
        "VIP2": "vip_two",
        "VIP3": "vip_three",
        "VIP4": "vip_four",
        "VIP5": "vip_five",
        "VIP6": "vip_six",
        "VIP7": "vip_seven",
        "VIP8": "vip_eight",
        "VIP9": "vip_nine",
        "VIP10": "vip_ten",
        "None": "vip_nine",
    },

    "credit_rate": {
        "CWXY-3": "cwxy_minus_thrid",
        "CWXY-2": "cwxy_minus_two",
        "CWXY-1": "cwxy_minus_one",
        "CWXY0": "cwxy_zero",
        "CWXY1": "cwxy_one",
        "CWXY2": "cwxy_two",
        "CWXY3": "cwxy_three",
        "CWXY4": "cwxy_four",
        "CWXY5": "cwxy_five",
        "CWXY6": "cwxy_six",
        "CWXY7": "cwxy_seven",
        "CWXY8": "cwxy_eight",
        "CWXY9": "cwxy_nine",
        "CWXY10": "cwxy_ten",
        "CWXY13": "cwxy_thirteen",
        "CWXY16": "cwxy_sixteen",
        "CWXY17": "cwxy_seventeen",
        "CWXY19": "cwxy_nineteen",
        "None": "cwxy_unknown",
    },
}