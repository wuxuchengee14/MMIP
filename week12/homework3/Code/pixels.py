"""Evaluate a deliberately small Python array-program subset for generated image code."""
import ast
import operator

import numpy as np
from PIL import Image


def channel(image,index):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or type(index) is not int or index not in (0,1,2):
        raise ValueError('channel(image, index) needs an RGB array and index 0–2')
    return image[:,:,index].astype(np.int32)


def paint(image,mask,color):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[-1]!=3:
        raise ValueError('paint needs an RGB input image')
    if not isinstance(mask,np.ndarray) or mask.dtype!=np.bool_ or mask.shape!=image.shape[:2]:
        raise ValueError('paint needs a boolean mask matching the image geometry')
    if not isinstance(color,tuple) or len(color)!=3 or any(type(c) is not int or not 0<=c<=255 for c in color):
        raise ValueError('paint color must be an RGB triple')
    result=image.copy();result[mask]=color
    return result


FUNCTIONS={'channel':channel,'maximum':np.maximum,'minimum':np.minimum,'paint':paint}
OPERATORS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Gt:operator.gt,ast.Lt:operator.lt,
           ast.GtE:operator.ge,ast.LtE:operator.le,ast.Eq:operator.eq}


def interpret(source,image):
    if len(source)>1800:
        raise ValueError('Generated program is too long')
    parsed=ast.parse(source,mode='exec')
    if not 1<=len(parsed.body)<=12 or sum(1 for _ in ast.walk(parsed))>140:
        raise ValueError('Generated program exceeds the statement budget')
    variables={'img':np.asarray(image,dtype=np.uint8)}

    def expression(node):
        if isinstance(node,ast.Name) and node.id in variables:
            return variables[node.id]
        if isinstance(node,ast.Constant) and type(node.value) is int and -1024<=node.value<=1024:
            return node.value
        if isinstance(node,ast.Tuple) and len(node.elts)==3:
            return tuple(expression(item) for item in node.elts)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*(expression(arg) for arg in node.args))
        if isinstance(node,ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](expression(node.left),expression(node.right))
        if isinstance(node,ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in OPERATORS:
            return OPERATORS[type(node.ops[0])](expression(node.left),expression(node.comparators[0]))
        raise ValueError(f'Unsupported Python expression {type(node).__name__}')

    for statement in parsed.body:
        if not isinstance(statement,ast.Assign) or len(statement.targets)!=1 or not isinstance(statement.targets[0],ast.Name):
            raise ValueError('Only simple variable assignments are permitted')
        var=statement.targets[0].id
        if var in {'img',*FUNCTIONS} or var.startswith('_'):
            raise ValueError('Read-only variable or primitive')
        variables[var]=expression(statement.value)
    result=variables.get('result')
    if not isinstance(result,np.ndarray) or result.dtype!=np.uint8 or result.shape!=variables['img'].shape:
        raise ValueError('Assign an RGB uint8 image matching img to result')
    return Image.fromarray(result)
