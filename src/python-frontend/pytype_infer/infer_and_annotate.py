import ast, argparse
from .annotate_ast import annotate_ast
from pathlib import Path


def annotate_tree(tree: ast.Module,
                  filename=None,
                  module_name=None,
                  defer_function_signatures=False) -> ast.Module:
    """
    Runs the inference algorithm and injects AnnAssign / FunctionDef.arg.annotation / FunctionDef.returns nodes etc.
    Returns the AST Module.
    """

    if (module_name is None and filename is not None):
        module_name = Path(filename).stem

    return annotate_ast(
        tree,
        opts={
            "filename": filename,
            "module_name": module_name,
            "defer_function_signatures": defer_function_signatures
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='infile', required=True)
    p.add_argument('--out', dest='outfile', required=True)
    args = p.parse_args()
    src = open(args.infile, 'r', encoding='utf-8').read()
    tree = ast.parse(src)
    module_name = Path(args.infile).stem
    annotated = annotate_tree(tree, module_name=module_name)
    s = ast.unparse(annotated)
    open(args.outfile, 'w', encoding='utf-8').write(s)
    print('Wrote', args.outfile)


if __name__ == '__main__':
    main()
