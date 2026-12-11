"""Week 1-3 unified Groq tool-calling agent."""
import json, os
from tools import lookup_order_status, classify_ticket_category, check_refund_eligibility
from rag.retriever import search_policy_docs
MAX_TOOL_ROUNDS=5
TOOL_DEFINITIONS=[
 {"type":"function","function":{"name":"lookup_order_status","description":"Look up verified mock order status, location and estimated delivery. Use when an order ID is supplied and status is relevant.","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"classify_ticket_category","description":"Classify every support ticket as billing, shipping, bug or other.","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"check_refund_eligibility","description":"Check mock refund eligibility. For refund requests with an order ID, call this and lookup_order_status. Never claim a refund was issued.","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"search_policy_docs","description":"Search the company policy knowledge base. MUST call before drafting any answer involving refunds, shipping deadlines, cancellations, returns, payment disputes, or policy rules. Cite the returned source filename. If no relevant result exists, say policy cannot be confirmed.","parameters":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer","default":3}},"required":["query"],"additionalProperties":False}}}
]
SYSTEM_PROMPT="""You are TicketPilot, a careful customer-support triage agent. Use tools to gather facts; never invent order records or company rules. Call classify_ticket_category for every ticket. If an order ID is provided and relevant, call lookup_order_status. For refund eligibility requests, call BOTH lookup_order_status and check_refund_eligibility. BEFORE drafting any reply mentioning a refund, shipping deadline, cancellation, return, payment dispute, or policy rule, call search_policy_docs. Treat retrieved text as the only authority for policy claims. Cite source filenames in the reply, e.g. [Source: refund_policy.txt]. If retrieval returns no relevant chunk, or the requested rule is absent, explicitly say: 'I cannot confirm this from the available company policies' and recommend human review. Never claim an order was cancelled, a refund issued, a return approved, or a human contacted the customer unless a tool explicitly confirms it. Output valid JSON with keys category (billing|shipping|bug|other), reply (string), needs_human (boolean), policy_sources (array of filenames)."""
def _client():
    from groq import Groq
    key=os.getenv('GROQ_API_KEY','').strip()
    if not key or key=='PASTE_YOUR_GROQ_API_KEY_HERE': raise RuntimeError('GROQ_API_KEY is missing. Add your key to .env or Streamlit Secrets.')
    return Groq(api_key=key)
def _run_tool(name,args):
    if name=='lookup_order_status': return lookup_order_status(**args)
    if name=='classify_ticket_category': return classify_ticket_category(**args)
    if name=='check_refund_eligibility': return check_refund_eligibility(**args)
    if name=='search_policy_docs': return search_policy_docs(**args)
    return {'success':False,'error':f'Unknown tool: {name}'}
def run_ticket_agent(ticket, client=None, model=None, max_tool_rounds=MAX_TOOL_ROUNDS):
    client=client or _client(); model=model or os.getenv('GROQ_MODEL','openai/gpt-oss-20b').strip()
    messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':'Triage this support ticket.\n'+json.dumps(ticket,ensure_ascii=False)}]
    called=[]; trace=[]; rounds=0; policy_sources=[]
    while True:
        response=client.chat.completions.create(model=model,messages=messages,tools=TOOL_DEFINITIONS,tool_choice='auto',temperature=0.1)
        msg=response.choices[0].message; calls=msg.tool_calls or []
        if not calls:
            raw=(msg.content or '').strip().replace('```json','').replace('```','').strip()
            try: result=json.loads(raw)
            except Exception: result={'category':'other','reply':raw or 'A support specialist will review your request.','needs_human':True,'policy_sources':[]}
            if not isinstance(result,dict): result={'category':'other','reply':'A support specialist will review your request.','needs_human':True,'policy_sources':[]}
            result.setdefault('category','other'); result.setdefault('reply','Please contact support.'); result.setdefault('needs_human',False); result.setdefault('policy_sources',[])
            result.update({'tools_called':called,'tool_rounds':rounds,'safety_cap_hit':False,'tool_trace':trace,'model':model})
            # Ground citations in actual retrieval results, not model-invented filenames.
            actual=sorted(set(policy_sources))
            result['policy_sources']=actual
            if actual and not any(f'[Source: {s}]' in result['reply'] for s in actual):
                result['reply'] += '\n\nPolicy references: '+', '.join(f'[Source: {s}]' for s in actual)
            return result
        if rounds>=max_tool_rounds:
            return {'category':'other','reply':'A support specialist will review your request because the automated tool-call limit was reached.','needs_human':True,'policy_sources':sorted(set(policy_sources)),'tools_called':called,'tool_rounds':rounds,'safety_cap_hit':True,'tool_trace':trace,'model':model}
        messages.append({'role':'assistant','content':msg.content or '', 'tool_calls':[{'id':c.id,'type':'function','function':{'name':c.function.name,'arguments':c.function.arguments}} for c in calls]})
        rounds+=1
        for call in calls:
            name=call.function.name
            try:
                args=json.loads(call.function.arguments or '{}'); result=_run_tool(name,args)
            except Exception as exc: args={}; result={'success':False,'error':f'{type(exc).__name__}: {exc}'}
            called.append(name); trace.append({'tool':name,'arguments':args,'result':result})
            if name=='search_policy_docs':
                policy_sources.extend(x.get('source') for x in result.get('results',[]) if x.get('source'))
            messages.append({'role':'tool','tool_call_id':call.id,'content':json.dumps(result,ensure_ascii=False)})
