"""
Tạo dữ liệu demo CSV.

Mục tiêu:
- Không cần MongoDB ở bước đầu.
- Tạo sẵn data/demo_data1.csv và data/demo_data2.csv.
- Mỗi file có cột order_no và data1 đúng format API/search cần.
"""

import copy
import os
import random
from pathlib import Path
import time
import traceback

from loguru import logger
import pandas as pd
import pymongo
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

DATA_DIR = Path("workspace/data") if Path("workspace").exists() else Path("data")

uri = 'mongodb://admin:92F767B6302F76A799A75447006AA59A@16.163.245.213:27017/ai-team?authSource=admin'
myclient = pymongo.MongoClient(uri)

colection = myclient['ai-team']['orders-v2']
requestedAt= {"$gt":'2026-02-01 00:00:00', "$lte":'2026-06-20 23:59:59'}
limitt=9999999
logger.info(f"-------------------------aiAuditReason-------------------------")
documents = colection.aggregate([
                    {
                        '$match': {
                            "requestedAt" : requestedAt,
                            # thêm điều kiện risk control 
                            # "aiAuditStatus": '假图',
                            "aiAuditReason": {"$in": [
                                # '运营平账放行-假图',
                                # '图片显示PCA异常',
                                # 'P图操作',
                                # '修改金额（图片金额编辑, 修图)',
                                # '假图'
                                 "结单-骗分",
                                      "运营平账放行-假图",
                                      "图片显示PCA异常",
                                      "P图操作",
                                      "修改金额（图片金额编辑, 修图）",
                                      "假图"
                                      
                                ]},
                            "groupName": {"$in":['KY']}
                        }
                    },
                    {"$project": {
                              "_id":0,
                                "orderNo":1
                        }},
                    {
                        "$limit": limitt
                    }
                ], hint={
                    # "aiAuditStatus": 1,
                    "aiAuditReason": 1,
                    "requestedAt": 1,
                    "groupName": 1,
                    })

orderNoAiAuditReason=[]
count=0
for doc in documents:
    if '_id' in doc:
        del doc['_id']
    orderNoAiAuditReason.append(doc['orderNo'])
    count+=1

logger.info(f"-------------------------aiAuditStatus-------------------------")

documents = colection.aggregate([
                    {
                        '$match': {
                            "requestedAt" : requestedAt,
                            "isFake": True,
                            "groupName": {"$in":['KY']}
                        }
                    },
                    {"$project": {
                              "_id":0,
                                "orderNo":1
                        }},
                    {
                        "$limit": limitt
                    }
                ], hint={
                    "aiAuditStatus": 1,
                    # "aiAuditReason": 1,
                    "requestedAt": 1,
                    "groupName": 1,
                    })

orderNoAiAuditStatus = []
count=0
for doc in documents:
    if '_id' in doc:
        del doc['_id']
    # print(doc['orderNo'])
    orderNoAiAuditStatus.append(doc['orderNo'])
    count+=1

logger.info(f"len(orderNoAiAuditReason): {len(orderNoAiAuditReason)}")
logger.info(f"len(orderNoAiAuditStatus): {len(orderNoAiAuditStatus)}")

from utils import data_default, gen_time_diff, analyze_game_info, text_value

uri2 = 'mongodb://admin:92F767B6302F76A799A75447006AA59A@16.162.10.69:27017'
myclient2 = pymongo.MongoClient(uri2)

colection2 = myclient2['minnu']['embed']

colection = myclient['ai-team']['classify_ocr']

def generate_csv(path: Path, order_no, status_order=None) -> None:
    rows = []
    documents = colection.aggregate([
                    {
                        '$match': {
                            "order_no" : {'$in':order_no},
                        }
                    },
                    # {"$project": {
                    #           "_id":0,
                    #             "orderNo":1
                    #     }},
                ], hint={
                    "order_no": 1,
                    })
    for doc in documents:
        try:
            # logger.info(doc['order_no'])
            data=copy.deepcopy(data_default)
            data['font_res.is_valid_font_easy_read']=doc.get('font_res',{}).get('is_valid_font_easy_read', None) if 'font_res' in doc and doc['font_res'] is not None else None
            data['font_res.font_prob']=doc.get('font_res',{}).get('font_prob', None) if 'font_res' in doc and doc['font_res'] is not None else None
            data['font_res.is_valid_font_margin']=doc.get('font_res',{}).get('is_valid_font_margin', None) if 'font_res' in doc and doc['font_res'] is not None else None
            data['font_res.font_id']=doc.get('font_res',{}).get('font_id', None) if 'font_res' in doc and doc['font_res'] is not None else None
            if doc['check_has_black_border']:
                data['check_has_black_border.is_valid_font_easy_read']=doc.get('check_has_black_border',{}).get('has_top_black_border', None) 
                data['check_has_black_border.has_bottom_black_border']=doc.get('check_has_black_border',{}).get('has_top_black_border', None) 
                data['check_has_black_border.has_left_black_border']=doc.get('check_has_black_border',{}).get('has_top_black_border', None) 
                data['check_has_black_border.has_right_black_border']=doc.get('check_has_black_border',{}).get('has_top_black_border', None) 
            
            if 'blurry_result' in doc and doc['blurry_result'] is not None: 
                for key in doc['blurry_result']:
                    data[f'blurry_result.{key}']=doc.get('blurry_result',{}).get(key, None) 
            if doc['kie_ser'] is not None:
                data['kie_ser.trans_money']=doc.get('kie_ser', {}).get('trans_money')
                data['order_confirm_time_diff_kie_ser_trans_time'] = gen_time_diff(doc.get('order_confirm_time'), doc.get('kie_ser', {}).get('trans_time'))
                data['kie_ser_trans_time_diff_certificate_edit_time'] = gen_time_diff(doc.get('kie_ser', {}).get('trans_time'), doc.get('certificate_edit_time'))
            
            if 'crypto_address_info' in doc and doc['crypto_address_info'] is not None and len(doc['crypto_address_info'])>0:
                data['crypto_address_count'] = doc['crypto_address_info'][-1]['crypto_address']

            if 'deposite_game_info' in doc and doc['deposite_game_info'] is not None and len(doc['deposite_game_info'])>0:
                ft_game_info=analyze_game_info(doc['deposite_game_info'])
                # $cls_ocr.info_new.category_ratio
                data['total_bet_amount'] = ft_game_info['total_bet_amount']
                data['total_bet_count'] = ft_game_info['total_bet_count']
                data['total_net_amount'] = ft_game_info['total_net_amount']
                data['number_game_count'] = ft_game_info['number_game_count']
                data['sports_bet_amount'] = ft_game_info['sports_bet_amount']
                data['sports_bet_count'] = ft_game_info['sports_bet_count']
                data['casino_bet_amount'] = ft_game_info['casino_bet_amount']
                data['casino_bet_count'] = ft_game_info['casino_bet_count']
                
                data['unique_category_count']=ft_game_info['unique_category_count']
                data['bet_order_amount_ratio']=data['total_bet_amount']/len(doc['deposite_game_info'])
            
            # 'certificate_create_time_diff_order_create_time':None,
            data['certificate_create_time_diff_order_create_time'] = gen_time_diff(doc.get('certificate_create_time'), doc.get('order_create_time'))
            # 'last_deposit_request_at_diff_register_time':None,
            # logger.info(doc.get('last_deposit_request_at'), doc.get('register_time'), 'check')
            data['last_deposit_request_at_diff_register_time'] = gen_time_diff(doc.get('last_deposit_request_at'), doc.get('register_time'))
            # 'order_create_time_diff_last_deposit_request_at':None,
            data['order_create_time_diff_last_deposit_request_at'] = gen_time_diff(doc.get('order_create_time'), doc.get('last_deposit_request_at'))
            # 'order_create_time_diff_register_time':None,
            data['order_create_time_diff_register_time'] = gen_time_diff(doc.get('order_create_time'), doc.get('register_time'))
            # 'certificate_edit_time_diff_certificate_create_time':None,
            data['certificate_edit_time_diff_certificate_create_time'] = gen_time_diff(doc.get('certificate_edit_time'), doc.get('certificate_create_time'))
            # 'order_confirm_time_diff_certificate_edit_time':None,
            data['order_confirm_time_diff_certificate_edit_time'] = gen_time_diff(doc.get('order_confirm_time'), doc.get('certificate_edit_time'))\
            ##### chưa biết #######
            # # 'order_create_time_diff_earliest_bind_time':None,
            # data['order_create_time_diff_earliest_bind_time'] = gen_time_diff(doc.get('order_confirm_time'), doc.get('earliest_bind_time'))
            # # 'order_create_time_diff_latest_bind_time':None,
            # data['order_create_time_diff_latest_bind_time'] = gen_time_diff(doc.get('order_confirm_time'), doc.get('latest_bind_time'))
            # # 'last_deposit_request_at_diff_latest_bind_time':None,
            # data['last_deposit_request_at_diff_latest_bind_time'] = gen_time_diff(doc.get('last_deposit_request_at'), doc.get('latest_bind_time'))
            # # 'earliest_bind_time_diff_register_time':None,
            # data['earliest_bind_time_diff_register_time'] = gen_time_diff(doc.get('earliest_bind_time'), doc.get('register_time'))
            # # 'latest_bind_time_diff_register_time':None,
            # data['latest_bind_time_diff_register_time'] = gen_time_diff(doc.get('latest_bind_time'), doc.get('register_time'))
            
            # $cls_ocr.info_ocr.file_name_regex_type
            # $cls_ocr.info_ocr.file_name_scaled_flag
            data['file_name_regex_type'] = doc.get('file_name_regex_type')
            data['file_name_scaled_flag'] = doc.get('file_name_scaled_flag')
            
            data['bank_name_cn'] = doc.get('bank_name_cn')
            data['bank_name'] = doc.get('bank_name')
            data['order_status'] = doc.get('order_status')
            
            data['idx_url'] = text_value['idx_url'][str(doc.get('idx_url'))] if doc.get('idx_url') else text_value['idx_url']['None']#doc.get('idx_url')
            data['check_camera'] = text_value['check_camera'][str(doc.get('check_camera'))] if doc.get('check_camera') else text_value['check_camera']['None']
            data['member_grade'] = text_value['member_grade'][str(doc.get('member_grade'))] if doc.get('member_grade') else text_value['member_grade']['None']
            data['credit_rate'] = text_value['credit_rate'][str(doc.get('credit_rate'))] if doc.get('credit_rate') else text_value['credit_rate']['None']
            
            
            rows.append({'order_no': doc['order_no'], 'data1': ",".join(map(str, data.values()))})
            data['data1']= ",".join(map(str, data.values()))
            data['order_no']=doc['order_no']
            data['status_order']=status_order
            colection2.insert_many([data])
        except:
            var = traceback.format_exc()
            # logger.info(doc)
            logger.info(var)
            time.sleep(10)
            
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"rows to {path}")

# logger.info(orderNoAiAuditReason)
# logger.info(orderNoAiAuditStatus)
generate_csv(DATA_DIR / "orderNoAiAuditReason.csv", orderNoAiAuditReason, status_order='reason')
generate_csv(DATA_DIR / "orderNoAiAuditStatus.csv", orderNoAiAuditStatus, status_order='status')


