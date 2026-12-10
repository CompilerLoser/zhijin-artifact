"""Restricted AST analysis of the actual tensor-index producer, not plan annotations.
Supports affine anchor +/- bounded arange domains; unknown expressions fail closed.
The compressor's row independence is the one explicit operator-semantic adapter.
"""
import ast
from pathlib import Path

def derive(path):
    tree=ast.parse(Path(path).read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metadata')
    assigns={n.targets[0].id:n.value for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    anchor='ends'
    def expr(n):
        if isinstance(n,ast.Constant) and isinstance(n.value,int):return (0,n.value,n.value)
        if isinstance(n,ast.Subscript):return expr(n.value)
        if isinstance(n,ast.Name):
            if n.id==anchor:return (1,0,0)
            if n.id in assigns:return expr(assigns[n.id])
            raise ValueError('unsupported symbol '+n.id)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='arange':
            assert isinstance(n.args[0],ast.Constant) and len(n.args)==1
            return (0,0,n.args[0].value-1)
        if isinstance(n,ast.BinOp):
            a,l,u=expr(n.left);b,v,w=expr(n.right)
            if isinstance(n.op,ast.Add):return (a+b,l+v,u+w)
            if isinstance(n.op,ast.Sub):return (a-b,l-w,u-v)
            if isinstance(n.op,ast.Mult):
                if a==0 and l==u:
                    k=l; vals=[v*k,w*k];return (b*k,min(vals),max(vals))
                if b==0 and v==w:
                    k=v;vals=[l*k,u*k];return (a*k,min(vals),max(vals))
        raise ValueError('unsupported index expression '+ast.dump(n))
    coefficient,lower,upper=expr(assigns['ids'])
    assert coefficient==1 and upper<=0
    # Clipping negative IDs to zero cannot escape these bounds for nonnegative ends.
    return dict(kind='bounded_offset',anchor=anchor,offset=[lower,upper],
        expression=ast.unparse(assigns['ids']),validity=ast.unparse(assigns['valid']),
        assumptions=['anchor is a nonnegative token index','original validity mask retained','source clipping min=0'],
        propagation='Compressor softmax/reduction only over window positions; no cross-output-row interaction',
        grouping_rule='interval(anchor, ceil(total_source_rows/world_size))',
        source=str(path),supported_scope='this affine indexed compressor; unsupported expressions reject grouping')
