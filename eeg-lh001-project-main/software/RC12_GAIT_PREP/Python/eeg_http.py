"""Bounded read retries shared by platform and independent capture; standard library only."""
import http.client,json,time
from collections import deque
HTTP_EVENTS=deque(maxlen=2048)
TRANSIENT_ERRORS=(OSError,http.client.HTTPException)

def event(kind,**details):
    HTTP_EVENTS.append(dict(monotonic=time.monotonic(),kind=kind,**details))


def read_json(response):
    raw=response.read(32769)
    if len(raw)>32768:raise ValueError('设备状态响应超过长度限制。')
    try:
        value=json.loads(raw)
    except (ValueError,UnicodeError) as exc:
        raise ValueError('设备返回网页、空内容或损坏JSON；请确认热点和配套固件，不能据此认定RLD已关闭。') from exc
    if not isinstance(value,dict):raise ValueError('设备状态不是JSON对象。')
    return value


def request(host,port,route='/',method='GET',timeout=1.5):
    # Only read-only queries are retried. Never repeat an ambiguous ON command.
    attempts=3 if method=='GET' else 1
    for attempt in range(attempts):
        connection=http.client.HTTPConnection(host,port,timeout=timeout)
        try:
            connection.request(method,route)
            response=connection.getresponse()
            if response.status!=200:raise ValueError(f'设备HTTP {response.status}；命令未确认。')
            result=read_json(response)
            if attempt:event('HTTP_RECOVERED',method=method,route=route,attempt=attempt+1)
            return result
        except TRANSIENT_ERRORS as exc:
            event('HTTP_TRANSIENT',method=method,route=route,attempt=attempt+1,error=type(exc).__name__+': '+str(exc))
            if attempt+1==attempts:
                raise TimeoutError(f'{method} {route} 连续{attempts}次通信失败：{type(exc).__name__}: {exc}') from exc
            time.sleep(.2)
        finally:connection.close()


