"""Run fixed majority-vote cases on inspectable, restricted Python function definitions."""
import ast
import builtins
import re
import signal

CASES=(([7],7),([3,2,3],3),([2,2,1,1,1,2,2],2),([-1,2,-1,3,-1],-1),([0,3,0,3,3,3,0],3))
ALLOWED=(ast.FunctionDef,ast.arguments,ast.arg,ast.For,ast.While,ast.If,ast.Assign,ast.AnnAssign,
         ast.AugAssign,ast.Return,ast.Expr,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Compare,
         ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.Is,ast.IsNot,ast.In,
         ast.BinOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.UnaryOp,ast.USub,
         ast.BoolOp,ast.And,ast.Or,ast.Not,ast.IfExp,ast.Call,ast.Attribute,ast.Subscript,
         ast.Tuple,ast.List,ast.Break,ast.Continue,ast.Pass)
BUILTINS={"len":len,"range":range,"enumerate":enumerate,"int":int,"list":list}

def grade(text):
    blocks=re.findall(r'^```(?:python3?|py)?[ \t]*\n(.*?)(?:^```|\Z)',text,re.S|re.M|re.I)
    if not blocks:
        blocks=[text]
    for block in blocks:
        try:
            parsed=ast.parse(block)
        except SyntaxError:
            continue
        for fn in parsed.body:
            if not isinstance(fn,ast.FunctionDef) or len(fn.args.args)!=1:
                continue
            # Strip only type annotations. No decorators, defaults, global state or imports.
            if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults:
                continue
            fn.returns=None
            fn.args.args[0].annotation=None
            nodes=list(ast.walk(fn))
            if any(not isinstance(v,ALLOWED) for v in nodes):
                continue
            if any(isinstance(v,ast.Name) and v.id.startswith("_") for v in nodes):
                continue
            if any(isinstance(v,ast.Attribute) and v.attr!="count" for v in nodes):
                continue
            if any(isinstance(v,ast.Call) and not (isinstance(v.func,ast.Name) and v.func.id in BUILTINS or
                   isinstance(v.func,ast.Attribute) and v.func.attr=="count") for v in nodes):
                continue
            module=ast.Module(body=[fn],type_ignores=[])
            env={"__builtins__":BUILTINS}
            def expire(*_args):
                raise TimeoutError
            old=signal.signal(signal.SIGALRM,expire)
            try:
                signal.setitimer(signal.ITIMER_REAL,.25)
                exec(compile(module,"<majority_answer>","exec"),env)
                answers=[env[fn.name](list(items)) for items,_ in CASES]
                return {"function":fn.name,"cases_passed":sum(a==b for a,(_,b) in zip(answers,CASES)),
                        "cases":len(CASES),"code":ast.unparse(fn)}
            except (TypeError,ValueError,NameError,IndexError,ArithmeticError,TimeoutError) as e:
                return {"function":fn.name,"error":type(e).__name__}
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,old)
    return {"function":None}
