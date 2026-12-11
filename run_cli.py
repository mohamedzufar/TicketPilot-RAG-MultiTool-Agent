import json
from pathlib import Path
from dotenv import load_dotenv
from agent import run_ticket_agent
load_dotenv()
for ticket in json.loads(Path('tickets.json').read_text(encoding='utf-8')):
    print('\n'+'='*72, ticket['ticket_id'], ticket['subject'])
    print(json.dumps(run_ticket_agent(ticket),indent=2,ensure_ascii=False))
