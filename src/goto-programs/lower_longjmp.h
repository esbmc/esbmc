#pragma once

#include <goto-programs/goto_program.h>

class goto_functionst;
class contextt;

/// Numbers a block \p block that added the instructions of \p body after the
/// first \p before: its own declarations record the number, and each setjmp
/// call the numbers of all blocks around it. lower_longjmp tells from these
/// which locals a jump leaves. A no-op for a program that does not declare
/// longjmp.
void mark_longjmp_block(
  const contextt &context,
  goto_programt &body,
  size_t before,
  unsigned block);

/// Lower longjmp's non-local transfer of control to guarded gotos.
///
/// The setjmp model stores a fresh token in the jmp_buf, which each call site
/// copies into a frame-local slot. The longjmp model arms
/// __ESBMC_longjmp_{pending,token,value}. After every call, a pending longjmp
/// branches to its function's dispatch block, which resumes after the setjmp
/// site whose slot holds the token, with the longjmp value as setjmp's result,
/// or else returns so the caller dispatches in turn. The locals of the blocks
/// the jump leaves die on the way. A no-op for a program that never refers to
/// longjmp.
void lower_longjmp(goto_functionst &goto_functions, contextt &context);
