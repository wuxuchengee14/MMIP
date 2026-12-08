"""Five read-only 3C store functions for the homework's fictional workflow."""
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import Tool

PRODUCTS={'D4':{'name':'Dock D4','unit_ntd':1290,'ports':'HDMI 2、USB-C','stock':7},
          'K2':{'name':'Key Mini K2','unit_ntd':799,'ports':'Bluetooth','stock':3}}
ORDERS={'R104':{'sku':'D4','status':'已送達','delivered':'2026-12-02','carrier':'EriXNet Logistics'}}
AS_OF=date(2026,12,7)


def lookup_product(sku:str):
    item=PRODUCTS[sku.upper()]
    return {'sku':sku.upper(),'name':item['name'],'unit_ntd':item['unit_ntd'],'ports':item['ports']}


def check_stock(sku:str):
    return {'sku':sku.upper(),'stock':PRODUCTS[sku.upper()]['stock']}


def quote_cart(sku:str,quantity:int):
    if not 1<=quantity<=100:
        raise ValueError('quantity must be 1 through 100')
    subtotal=PRODUCTS[sku.upper()]['unit_ntd']*quantity
    shipping=0 if subtotal>=2000 else 80
    return {'sku':sku.upper(),'quantity':quantity,'subtotal_ntd':subtotal,'shipping_ntd':shipping,'total_ntd':subtotal+shipping}


def track_order(order:str):
    item=ORDERS[order.upper()]
    return {'order':order.upper(),'status':item['status'],'delivered':item['delivered'],'carrier':item['carrier']}


def check_return(order:str):
    from datetime import timedelta
    item=ORDERS[order.upper()]
    deadline=date.fromisoformat(item['delivered'])+timedelta(days=7)
    return {'order':order.upper(),'eligible':AS_OF<=deadline,'deadline':deadline.isoformat(),'as_of':AS_OF.isoformat()}


def tools():
    return [Tool('lookup_product','Find product name and listed unit price by sku D4 or K2.',lookup_product),
            Tool('check_stock','Read available warehouse units by sku.',check_stock),
            Tool('quote_cart','Quote a quantity including shipping and total in NTD.',quote_cart),
            Tool('track_order','Read delivery status, carrier and delivered date by order ID.',track_order),
            Tool('check_return','Read eligibility and last return application day for an order.',check_return)]
