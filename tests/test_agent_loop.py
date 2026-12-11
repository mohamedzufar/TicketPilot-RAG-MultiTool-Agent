from types import SimpleNamespace
import json
from agent import run_ticket_agent
class FakeClient:
    def __init__(self): self.chat=SimpleNamespace(completions=self); self.calls=0
    def create(self,**kwargs):
        self.calls+=1
        call=SimpleNamespace(id=f'x{self.calls}',function=SimpleNamespace(name='classify_ticket_category',arguments=json.dumps({'text':'general'})))
        msg=SimpleNamespace(content='',tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
def test_safety_cap():
    fake=FakeClient(); result=run_ticket_agent({'subject':'confusing','body':'help','order_id':None},client=fake,model='fake',max_tool_rounds=2)
    assert result['safety_cap_hit'] and result['tool_rounds']==2 and fake.calls==3
