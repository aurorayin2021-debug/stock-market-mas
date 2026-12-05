"""OpenAI Chat Completions client with per-request usage records."""
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from model_client import ModelClient
from agents import news_agent, kline_agent, standard_relation_agent, market_agent, manager_agent_v2

class OpenAILunaClient(ModelClient):
    def __init__(self, *, api_key, usage_path):
        super().__init__(base_url='https://api.openai.com/v1', api_key=api_key, timeout=120)
        self.usage_path = Path(usage_path)
        self._lock = threading.Lock()

    @staticmethod
    def _role(messages):
        text = str(messages[0].get('content','')) if messages else ''
        for name, prompt in (('news',news_agent.PROMPT),('kline',kline_agent.PROMPT),
                             ('relation',standard_relation_agent.PROMPT),('market',market_agent.PROMPT),
                             ('manager',manager_agent_v2.PROMPT)):
            if text.startswith(prompt): return name
        if text.startswith('You are a stock prediction reflection analyst.'): return 'reflection'
        return 'unknown'

    def chat(self, *, model, messages, tools=None, tool_choice=None):
        role = self._role(messages)
        effort = 'low' if role in ('manager','reflection') and tools is None else 'none'
        limit = 2500 if role == 'reflection' else 1500
        data = {'model':model,'messages':messages,'reasoning_effort':effort,'max_completion_tokens':limit}
        if tools is not None: data['tools'] = tools
        if tool_choice is not None: data['tool_choice'] = tool_choice
        req = Request(self.base_url+'/chat/completions', data=json.dumps(data,ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization':'Bearer '+self._api_key,'Content-Type':'application/json'},method='POST')
        try:
            with urlopen(req,timeout=self.timeout) as response: result=json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'OpenAI API HTTP {exc.code}') from exc
        except URLError as exc:
            raise RuntimeError('连接模型 API 失败') from exc
        record = {'time_utc':datetime.now(timezone.utc).isoformat(), 'role':role,
                  'model':result.get('model'), 'effort':effort, 'usage':result.get('usage',{}),
                  'finish_reason':result.get('choices',[{}])[0].get('finish_reason')}
        with self._lock:
            self.usage_path.parent.mkdir(parents=True,exist_ok=True)
            with self.usage_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        try: choice=result['choices'][0]; message=choice['message']
        except (KeyError,IndexError,TypeError) as exc: raise ValueError('invalid OpenAI response') from exc
        if choice.get('finish_reason') == 'length': raise ValueError('OpenAI response reached token limit')
        if not isinstance(message,dict): raise ValueError('invalid OpenAI message')
        if message.get('tool_calls'):
            return {'role':'assistant','content':message.get('content'), 'tool_calls':message['tool_calls']}
        return message
