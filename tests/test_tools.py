from tools import lookup_order_status, classify_ticket_category, check_refund_eligibility

def test_order_lookup():
    assert lookup_order_status('a123')['success']
    assert not lookup_order_status('XYZ999')['success']
def test_classification():
    assert classify_ticket_category('refund payment')['category']=='billing'
    assert classify_ticket_category('late package delivery')['category']=='shipping'
    assert classify_ticket_category('app crash error')['category']=='bug'
    assert classify_ticket_category('hello there')['category']=='other'
def test_refund():
    assert check_refund_eligibility('A125')['eligible']
    assert not check_refund_eligibility('A123')['eligible']
