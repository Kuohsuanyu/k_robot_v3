import re
TOK=re.compile(r'"((?:\\.|[^"\\])*)"|([()])|([^\s()"]+)')
class Q(str): pass
def parse(s):
    st=[[]]
    for m in TOK.finditer(s):
        if m.group(2)=='(': st.append([])
        elif m.group(2)==')': x=st.pop(); st[-1].append(x)
        elif m.group(3) is not None: st[-1].append(m.group(3))
        else: st[-1].append(Q(m.group(1)))
    return st[0][0]
def dump(x,ind=0):
    if isinstance(x,Q): return '"'+x+'"'
    if isinstance(x,str): return x
    if all(not isinstance(i,list) for i in x): return '('+' '.join(dump(i) for i in x)+')'
    out='('+' '.join(dump(i) for i in x if False)
    parts=[]; 
    for i in x: parts.append(('\n'+'\t'*(ind+1) if isinstance(i,list) else (' ' if parts else ''))+dump(i,ind+1))
    return '('+''.join(parts)+'\n'+'\t'*ind+')'
def kids(x,k): return [i for i in x if isinstance(i,list) and i and i[0]==k]
def kid(x,k):
    r=kids(x,k); return r[0] if r else None
