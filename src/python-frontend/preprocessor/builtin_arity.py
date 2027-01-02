"""Raise TypeError for a builtin called with a number of arguments it does not take.

The models of the builtins read the arguments they need and ignore the rest, so `len(a, b)`
was `len(a)`. Such a call is replaced by one of a function that raises TypeError. The call
passes on the arguments that call something, so what they do still happens first.
"""

import ast

from preprocessor.binding_sites import binding_sites, has_star_import
from preprocessor.not_callable_values import _preamble, _replace

_PREFIX = "_esbmc_wrong_argument_count"
_ANY = float("inf")
# name -> fewest and most positional arguments, type of the result. The converter refuses
# such a call of range() or enumerate() itself.
_ARITIES = {
    "abs": (1, 1, "int"),
    "all": (1, 1, "bool"),
    "any": (1, 1, "bool"),
    "ascii": (1, 1, "str"),
    "bin": (1, 1, "str"),
    "bool": (0, 1, "bool"),
    "callable": (1, 1, "bool"),
    "chr": (1, 1, "str"),
    "dict": (0, 1, "dict"),
    "divmod": (2, 2, "tuple"),
    "filter": (2, 2, "list"),
    "float": (0, 1, "float"),
    "frozenset": (0, 1, "set"),
    "getattr": (2, 3, None),
    "hasattr": (2, 2, "bool"),
    "hash": (1, 1, "int"),
    "hex": (1, 1, "str"),
    "id": (1, 1, "int"),
    "input": (0, 1, "str"),
    "int": (0, 2, "int"),
    "isinstance": (2, 2, "bool"),
    "issubclass": (2, 2, "bool"),
    "iter": (1, 2, None),
    "len": (1, 1, "int"),
    "list": (0, 1, "list"),
    "map": (2, _ANY, "list"),
    "max": (1, _ANY, None),
    "min": (1, _ANY, None),
    "next": (1, 2, None),
    "oct": (1, 1, "str"),
    "ord": (1, 1, "int"),
    "pow": (2, 3, "int"),
    "repr": (1, 1, "str"),
    "reversed": (1, 1, "list"),
    "round": (1, 2, "int"),
    "set": (0, 1, "set"),
    "setattr": (3, 3, None),
    "sorted": (1, 1, "list"),
    "str": (0, 3, "str"),
    "sum": (1, 2, "int"),
    "tuple": (0, 1, "tuple"),
}


def _wrong_count(call):
    """Whether `call`, of a builtin in the table, passes too few or too many arguments."""
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return False
    fewest, most, _ = _ARITIES[call.func.id]
    return len(call.args) > most or (len(call.args) < fewest and not call.keywords)


def _raiser(call, index):
    """A function that raises TypeError where `call` stands, and the call of it."""
    name = f"{_PREFIX}_{index}"
    effects = [
        arg for arg in call.args + [kw.value for kw in call.keywords] if any(
            isinstance(node, (ast.Call, ast.NamedExpr, ast.Await)) for node in ast.walk(arg))
    ]
    params = ", ".join(f"_esbmc_p{i}" for i in range(len(effects)))
    result = _ARITIES[call.func.id][2]
    message = f"{call.func.id}() called with {len(call.args)} positional arguments"
    definition = ast.parse(f"def {name}({params}){f' -> {result}' if result else ''}:\n"
                           f"    raise TypeError({message!r})\n").body[0]
    for node in ast.walk(definition):
        ast.copy_location(node, call)
    return definition, ast.Call(ast.Name(name, ast.Load()), effects, [])


def raise_for_wrong_argument_counts(module):
    """Replace each call of a builtin that passes a number of arguments it does not take."""
    calls = [(node, field) for node in ast.walk(module) for field in ast.iter_child_nodes(node)
             if isinstance(field, ast.Call) and isinstance(field.func, ast.Name)
             and field.func.id in _ARITIES and _wrong_count(field)]
    if not calls or has_star_import(module):
        return
    bound = binding_sites(module)
    definitions = []
    for parent, call in calls:
        if call.func.id in bound:
            continue
        definition, raising = _raiser(call, len(definitions))
        _replace(parent, call, ast.copy_location(raising, call))
        definitions.append(definition)
    first = _preamble(module)
    module.body[first:first] = definitions
    ast.fix_missing_locations(module)
