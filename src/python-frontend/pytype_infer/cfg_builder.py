import ast
from dataclasses import dataclass


class Block:

    def __init__(self):
        self.stmts = [
        ]  # list of AST nodes; first item may be a condition object stored as ('cond', node)
        self.succ = []  # successor block indices
        self.pred = []
         
        

class CFG:

    def __init__(self):
        self.blocks = []
        #Keeps track of the relationship between different blocks belonging to the same CFG
        self.return_commit_blocks: dict[int, int] = {} 

@dataclass
class LoopContext:
    header: int
    break_target: int
    continue_target: int
    final_boundary: "FinallyContext | None" = None


@dataclass
class FinallyContext:
    body: list[ast.stmt]
    outer: "FinallyContext | None " = None
    lexical_loop: LoopContext | None = None


class UnsupportedCFGError(RuntimeError):
    pass


#look for the set, append etc methods fro dataflow
def add_edge(cfg: CFG, src_idx: int | None, dst_idx: int | None):

    if src_idx is None or dst_idx is None:
        return

    if dst_idx not in cfg.blocks[src_idx].succ:
        cfg.blocks[src_idx].succ.append(dst_idx)

    if src_idx not in cfg.blocks[dst_idx].pred:
        cfg.blocks[dst_idx].pred.append(src_idx)

def function_needs_implicit_return(cfg: CFG, entry_idx: int, tail_idx: int | None ) -> bool:
    
    """Determine whether ther control flow can reach the
        end of the function body without an explicit return."""

    if tail_idx is None:
        return False

    reachable_blocks = collect_reachable_blocks(cfg, entry_idx,)


    return tail_idx in reachable_blocks


def build_cfg_for_function(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> CFG:
    cfg = CFG()

    entry_idx = new_block(cfg)
    exit_idx = new_block(cfg)

    tail = build_statements(
        func_node.body,
        cfg,
        entry_idx,
        None,
        exit_idx,
        None,
    )

    if tail is not None:

        if function_needs_implicit_return(
            cfg,
            entry_idx,
            tail,
        ):
            implicit_return = ast.Return(value=None)

            ast.copy_location(
                implicit_return,
                func_node,
            )

            cfg.blocks[tail].stmts.append(
                implicit_return
            )

        add_edge(cfg, tail, exit_idx)

    return cfg


def new_block(cfg):
    block = Block()
    cfg.blocks.append(block)
    return len(cfg.blocks) - 1


def build_while(
    cfg: CFG,
    stmt: ast.While,
    current_idx: int,
    outer_loop: LoopContext | None = None,
    function_exit_idx: int | None = None,
    finally_ctx=None,
) -> int | None:

    header_idx = len(cfg.blocks)
    cfg.blocks.append(Block())
    add_edge(cfg, current_idx, header_idx)

    cfg.blocks[header_idx].stmts.append(("cond", stmt.test))

    body_idx = len(cfg.blocks)
    cfg.blocks.append(Block())

    exit_idx = len(cfg.blocks)
    cfg.blocks.append(Block())

    add_edge(cfg, header_idx, body_idx)

    if stmt.orelse:
        else_idx = len(cfg.blocks)
        cfg.blocks.append(Block())

        add_edge(cfg, header_idx, else_idx)
    else:
        else_idx = None
        add_edge(cfg, header_idx, exit_idx)

    loop_ctx = LoopContext(
        header=header_idx,
        break_target=exit_idx,
        continue_target=header_idx,
        final_boundary=finally_ctx
    )

    body_tail = build_statements(
        stmt.body,
        cfg,
        body_idx,
        loop_ctx,
        function_exit_idx,
        finally_ctx,
    )

    if body_tail is not None:
        add_edge(cfg, body_tail, header_idx)

    if else_idx is not None:
        else_tail = build_statements(
            stmt.orelse,
            cfg,
            else_idx,
            outer_loop,
            function_exit_idx,
            finally_ctx,
        )

        if else_tail is not None:
            add_edge(cfg, else_tail, exit_idx)

    if not cfg.blocks[exit_idx].pred:
        return None
        
    return exit_idx


def build_for(
    cfg: CFG,
    stmt: ast.For,
    current_idx: int,
    outer_loop: LoopContext | None,
    function_exit_idx: int | None = None,
    finally_ctx=None,
) -> int | None:

    header_idx = len(cfg.blocks)
    cfg.blocks.append(Block())
    add_edge(cfg, current_idx, header_idx)

    cfg.blocks[header_idx].stmts.append(("for", stmt.target, stmt.iter))

    body_idx = len(cfg.blocks)
    cfg.blocks.append(Block())

    exit_idx = len(cfg.blocks)
    cfg.blocks.append(Block())

    add_edge(cfg, header_idx, body_idx)

    if stmt.orelse:
        else_idx = new_block(cfg)
        add_edge(cfg, header_idx, else_idx)
    else:
        else_idx = None
        add_edge(cfg, header_idx, exit_idx)

    loop_ctx = LoopContext(
        header=header_idx,
        break_target=exit_idx,
        continue_target=header_idx,
        final_boundary=finally_ctx
    )

    body_tail = build_statements(
        stmt.body,
        cfg,
        body_idx,
        loop_ctx,
        function_exit_idx,
        finally_ctx,
    )

    if body_tail is not None:
        add_edge(
            cfg,
            body_tail,
            header_idx,
        )

    if else_idx is not None:
        else_tail = build_statements(
            stmt.orelse,
            cfg,
            else_idx,
            outer_loop,
            function_exit_idx,
            finally_ctx,
        )

        if else_tail is not None:
            add_edge(
                cfg,
                else_tail,
                exit_idx,
            )
    if not cfg.blocks[exit_idx].pred:
        return None

    return exit_idx


def build_statements(statements,
                     cfg,
                     current_idx: int,
                     loop_ctx: LoopContext | None = None,
                     function_exit_idx: int | None = None,
                     finally_ctx: FinallyContext | None = None,):
    current = current_idx

    for stmt in statements:
        if current is None:
            break
        if isinstance(stmt, ast.If):
            current = build_if(stmt, cfg, current, loop_ctx, function_exit_idx, finally_ctx)
        elif isinstance(stmt, ast.While):
            current = build_while(
                cfg,
                stmt,
                current,
                loop_ctx,
                function_exit_idx,
                finally_ctx,
            )
        elif isinstance(stmt, ast.For):
            current = build_for(cfg, stmt, current, loop_ctx, function_exit_idx, finally_ctx)
        elif isinstance(stmt, ast.Break):
            if loop_ctx is None:
                raise RuntimeError("break outside loop")
            #add_edge(cfg, current, loop_ctx.break_target)
            route_control_transfer(cfg, current, loop_ctx.break_target, loop_ctx, function_exit_idx,
                                   finally_ctx)
            current = None
            continue
        elif isinstance(stmt, ast.Continue):
            if loop_ctx is None:
                raise RuntimeError("continue outside loop")

            route_control_transfer(cfg, current, loop_ctx.continue_target, loop_ctx,
                                   function_exit_idx, finally_ctx, final_boundary=loop_ctx.final_boundary,)
            #add_edge(cfg, current, loop_ctx.continue_target)
            current = None
            continue
            #return None
        elif isinstance(stmt, ast.Return):
            if function_exit_idx is None:
                raise UnsupportedCFGError("return without function exit")

            # Keep Return in the block so the solver
            # can still infer its return type.
            cfg.blocks[current].stmts.append(stmt)

            if finally_ctx is None:

                add_edge(
                    cfg,
                    current,
                    function_exit_idx,
                )

            else:

                # The return is committed only if control
                # reaches this block after executing finally.
                return_commit_idx = new_block(cfg)

                cfg.return_commit_blocks[current] = (
                    return_commit_idx
                )

                route_control_transfer(
                    cfg,
                    current,
                    return_commit_idx,
                    loop_ctx,
                    function_exit_idx,
                    finally_ctx,
                )

                add_edge(
                    cfg,
                    return_commit_idx,
                    function_exit_idx,
                )
            current = None

        elif isinstance(stmt, ast.Raise):
            cfg.blocks[current].stmts.append(stmt)
            current = None

        elif isinstance(stmt, ast.With):
            current = build_with(cfg, stmt, current, loop_ctx, function_exit_idx, finally_ctx)
        elif isinstance(stmt, ast.Try):
            current = build_try_statement(stmt, cfg, current, loop_ctx, function_exit_idx,
                                          finally_ctx)
        #else:
        #   cfg.blocks[current].stmts.append(stmt)
        elif isinstance(stmt, ast.AsyncFor):
            current = build_async_for(
                cfg,
                stmt,
                current,
                loop_ctx,
                function_exit_idx,
                finally_ctx,
            )

        elif isinstance(
                stmt,
            (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Assert, ast.Pass, ast.Delete),
        ):
            cfg.blocks[current].stmts.append(stmt)

        else:
            raise UnsupportedCFGError("unsupported statement in CFG: "
                                      f"{type(stmt).__name__}")

    return current


def route_control_transfer(
    cfg,
    current_idx,
    target_idx,
    loop_ctx,
    function_exit_idx,
    finally_ctx: FinallyContext | None,
    final_boundary: FinallyContext | None = None,
):
    """Route control through finally blocks that must
    execute before reaching the transfer destination."""
    if finally_ctx is None:
        add_edge(
            cfg,
            current_idx,
            target_idx,
        )
        return

    finally_entry = new_block(cfg)

    add_edge(
        cfg,
        current_idx,
        finally_entry,
    )

    final_tail = build_statements(
        finally_ctx.body,
        cfg,
        finally_entry,
        loop_ctx,
        function_exit_idx,
        finally_ctx.outer,
    )

    if final_tail is not None:
        route_control_transfer(
            cfg,
            final_tail,
            target_idx,
            loop_ctx,
            function_exit_idx,
            finally_ctx.outer,
            final_boundary=final_boundary,
        )

def collect_reachable_blocks(cfg:CFG, entry_idx: int, ) ->set[int]:
    """Collect all CFG blocks reachable from the given entry block through successor edges."""

    pending = [entry_idx]
    visited = set()
    
    while pending:
        current_idx = pending.pop()

        if current_idx in visited:
            continue

        visited.add(current_idx)

        pending.extend(cfg.blocks[current_idx].succ
                       )

    return visited    


def build_try_statement(stmt,
                        cfg,
                        current_idx,
                        outer_loop,
                        function_exit_idx=None,
                        outer_finally=None):
    """
    Build the CFG for:

        try:
            BODY
        except E1:
            HANDLER1
        except E2:
            HANDLER2
        else:
            ORELSE
        finally:
            FINALBODY
    """

    try_entry = new_block(cfg)
    after_try = new_block(cfg)

    add_edge(cfg, current_idx, try_entry)

    active_finally = outer_finally

    if stmt.finalbody:
        active_finally = FinallyContext(
            body=stmt.finalbody,
            outer=outer_finally,
            lexical_loop=outer_loop,
        )

    try_tail = build_statements(stmt.body, cfg, try_entry, outer_loop, function_exit_idx,
                                active_finally)

    # Normal completion of try -> try_end.
    #cfg.blocks[try_tail_idx].succ.append(try_end_idx)
    handler_entries: list[int] = []
    handler_tails: list[int] = []

    # Exception handlers.
    for handler in stmt.handlers:
        handler_idx = new_block(cfg)
        handler_entries.append(handler_idx)
        #add_edge(cfg, try_entry, handler_idx)

        handler_block = cfg.blocks[handler_idx]
        # `except X as e:`
        if handler.name is not None:
            cfg.blocks[handler_idx].stmts.append(
                ast.Assign(
                    targets=[ast.Name(
                        id=handler.name,
                        ctx=ast.Store(),
                    )],
                    value=ast.Name(
                        id="Exception",
                        ctx=ast.Load(),
                    ),
                ))

        #handler_idx = handler_block.index
        handler_tail = build_statements(
            handler.body,
            cfg,
            handler_idx,
            outer_loop,
            function_exit_idx,
            active_finally,
        )
        if handler_tail is not None:
            handler_tails.append(handler_tail)

        # Exception edge from the try region to the handler.
    for handler_idx in handler_entries:
        add_edge(cfg, try_entry, handler_idx)

    normal_tail = try_tail

    if try_tail is not None and stmt.orelse:
        else_entry = new_block(cfg)
        add_edge(cfg, try_tail, else_entry)

        normal_tail = build_statements(stmt.orelse, cfg, else_entry, outer_loop, function_exit_idx,
                                       active_finally)
    normal_tails = []

    if normal_tail is not None:
        normal_tails.append(normal_tail)

    normal_tails.extend(handler_tails)

    if not normal_tails:
        return None    

    if stmt.finalbody:
        finally_entry = new_block(cfg)

        for tail in normal_tails:
            add_edge(cfg, tail, finally_entry)

        final_tail = build_statements(
            stmt.finalbody,
            cfg,
            finally_entry,
            outer_loop,
            function_exit_idx,
            outer_finally,
            )

        if final_tail is not None:
                add_edge(
                    cfg,
                    final_tail,
                    after_try,
                )

    else:
        for handler_tail in normal_tails:
                add_edge(
                    cfg,
                    handler_tail,
                    after_try,
                )

    if not cfg.blocks[after_try].pred:
            return None

    return after_try


def is_terminal_statement(stmt):
    return isinstance(stmt, (ast.Return, ast.Raise))


def build_if(
    stmt: ast.If,
    cfg: CFG,
    current_idx: int,
    loop_ctx: LoopContext | None = None,
    function_exit_idx: int | None = None,
    finally_ctx=None,
) -> int | None:

    condition_idx = current_idx

    # The solver expects ("cond", ...) to be the first item
    # in a condition block.
    if cfg.blocks[current_idx].stmts:
        condition_idx = new_block(cfg)
        add_edge(cfg, current_idx, condition_idx)

    cfg.blocks[condition_idx].stmts.append(("cond", stmt.test))

    then_idx = new_block(cfg)
    else_idx = new_block(cfg)

    add_edge(cfg, condition_idx, then_idx)
    add_edge(cfg, condition_idx, else_idx)

    then_tail = build_statements(
        stmt.body,
        cfg,
        then_idx,
        loop_ctx,
        function_exit_idx,
        finally_ctx,
    )

    else_tail = build_statements(
        stmt.orelse,
        cfg,
        else_idx,
        loop_ctx,
        function_exit_idx,
        finally_ctx,
    )

    # Both branches terminate.
    if then_tail is None and else_tail is None:
        return None

    join_idx = new_block(cfg)

    if then_tail is not None:
        add_edge(cfg, then_tail, join_idx)

    if else_tail is not None:
        add_edge(cfg, else_tail, join_idx)

    return join_idx


def build_with(
    cfg: CFG,
    stmt: ast.With,
    current_idx: int,
    loop_ctx: LoopContext | None = None,
    function_exit_idx: int | None = None,
    finally_ctx=None,
) -> int | None:

    header_idx = new_block(cfg)
    body_idx = new_block(cfg)
    exit_idx = new_block(cfg)

    add_edge(cfg, current_idx, body_idx)

    cfg.blocks[header_idx].stmts.append(("with", stmt.items))

    add_edge(cfg, header_idx, body_idx)

    body_tail = build_statements(stmt.body, cfg, body_idx, loop_ctx, function_exit_idx, finally_ctx)

    if body_tail is not None:
        add_edge(cfg, body_tail, exit_idx)

    if not cfg.blocks[exit_idx].pred:
        return None

    return exit_idx


def build_async_for(
    cfg: CFG,
    stmt: ast.AsyncFor,
    current_idx: int,
    outer_loop: LoopContext | None = None,
    function_exit_idx: int | None = None,
    finally_ctx=None,
) -> int | None:

    header_idx = new_block(cfg)
    body_idx = new_block(cfg)
    exit_idx = new_block(cfg)

    add_edge(
        cfg,
        current_idx,
        header_idx,
    )

    cfg.blocks[header_idx].stmts.append((
        "async_for",
        stmt.target,
        stmt.iter,
    ))

    add_edge(
        cfg,
        header_idx,
        body_idx,
    )

    if stmt.orelse:
        else_idx = new_block(cfg)

        add_edge(
            cfg,
            header_idx,
            else_idx,
        )
    else:
        else_idx = None

        add_edge(
            cfg,
            header_idx,
            exit_idx,
        )

    loop_ctx = LoopContext(
        header=header_idx,
        break_target=exit_idx,
        continue_target=header_idx,
        final_boundary=finally_ctx,
    )

    body_tail = build_statements(
        stmt.body,
        cfg,
        body_idx,
        loop_ctx,
        function_exit_idx,
        finally_ctx,
    )

    if body_tail is not None:
        add_edge(
            cfg,
            body_tail,
            header_idx,
        )

    if else_idx is not None:
        else_tail = build_statements(
            stmt.orelse,
            cfg,
            else_idx,
            outer_loop,
            function_exit_idx,
            finally_ctx,
        )

        if else_tail is not None:
            add_edge(
                cfg,
                else_tail,
                exit_idx,
            )

    if not cfg.blocks[exit_idx].pred:
        return None

    return exit_idx
