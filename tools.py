"""Mock business tools used by the TicketPilot agent."""
from typing import Any
ORDERS = {
 "A123":{"order_id":"A123","status":"Shipped","location":"Chennai","estimated_delivery":"2026-12-15","amount":2499},
 "A124":{"order_id":"A124","status":"Processing","location":"Bengaluru","estimated_delivery":"2026-12-16","amount":1299},
 "A125":{"order_id":"A125","status":"Delivered","location":"Coimbatore","estimated_delivery":"2026-12-08","amount":899},
 "A126":{"order_id":"A126","status":"Out for Delivery","location":"Mumbai","estimated_delivery":"2026-12-13","amount":3499},
 "A127":{"order_id":"A127","status":"Cancelled","location":"Delhi","estimated_delivery":None,"amount":1599},
 "A128":{"order_id":"A128","status":"Delivered","location":"Hyderabad","estimated_delivery":"2026-12-07","amount":2199},
 "A129":{"order_id":"A129","status":"Processing","location":"Pune","estimated_delivery":"2026-12-17","amount":599},
}
REFUNDS={"A123":False,"A124":False,"A125":True,"A126":False,"A127":True,"A128":True,"A129":False}
def lookup_order_status(order_id:str)->dict[str,Any]:
    key=str(order_id or '').strip().upper()
    if key not in ORDERS: return {"success":False,"message":f"Order {key or '(empty)'} not found."}
    return {"success":True,"data":ORDERS[key].copy()}
def classify_ticket_category(text:str)->dict[str,Any]:
    s=(text or '').lower()
    rules={"billing":["refund","payment","charged","billing","invoice","money back","cancel","duplicate charge"],"shipping":["delivery","shipped","tracking","courier","package","parcel","not arrived","late","shipping"],"bug":["error","bug","crash","not working","broken","login","glitch"]}
    scores={k:sum(term in s for term in terms) for k,terms in rules.items()}
    category=max(scores,key=scores.get)
    if scores[category]==0: category='other'
    return {"success":True,"category":category,"keyword_scores":scores}
def check_refund_eligibility(order_id:str)->dict[str,Any]:
    key=str(order_id or '').strip().upper()
    if key not in ORDERS: return {"success":False,"eligible":False,"message":f"Order {key or '(empty)'} not found."}
    eligible=REFUNDS.get(key,False)
    return {"success":True,"order_id":key,"eligible":eligible,"message":"Eligible for refund review." if eligible else "Not eligible under the sample rules.","note":"Mock eligibility only; no real refund is performed."}
