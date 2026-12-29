#include <goto-programs/exception_globals.h>

#include <util/symtab/context.h>
#include <util/symtab/symbol.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>

namespace
{
/// Register one zero-initialised static global.
/// The exception state is per-thread: a propagating exception, its type and its
/// object belong to the thread that raised it, so the globals are thread-local.
/// symex routes thread-local globals to a per-thread instance (renaming.cpp),
/// so one thread cannot observe, catch, or clear another thread's in-flight
/// exception — which is what makes the lowered dispatch sound under
/// concurrency.
///
/// If @p id already exists it is a bare extern declaration (the OM
/// std::uncaught_exceptions() reads __ESBMC_exc_uncaught_count, so linking that
/// body pulls the declaration into the context before this pass runs).
/// move_symbol_to_context adopts this real definition over the extern decl
/// (its `s->is_extern && !symbol.is_extern` replace rule), so no manual upgrade
/// is needed.
void add_global(contextt &context, const char *id, const type2tc &type)
{
  symbolt sym;
  sym.id = id;
  sym.name = id;
  sym.mode = "C";
  sym.set_type(type);
  sym.set_value(gen_zero(type));
  sym.lvalue = true;
  sym.static_lifetime = true;
  sym.file_local = false;
  sym.is_thread_local = true;

  context.move_symbol_to_context(sym);
}

void add_extern_function(contextt &context, const char *id, const type2tc &type)
{
  if (context.find_symbol(id))
    return;

  symbolt sym;
  sym.id = id;
  sym.name = id;
  sym.mode = "C";
  sym.set_type(type);
  sym.lvalue = false;
  sym.static_lifetime = false;
  sym.file_local = false;
  sym.is_extern = true;

  context.move_symbol_to_context(sym);
}
} // namespace

void create_exception_state_symbols(contextt &context)
{
  add_global(context, exception_globals::thrown_id, get_bool_type());
  add_global(context, exception_globals::typeid_id, size_type2());
  add_global(
    context, exception_globals::value_id, pointer_type2tc(get_empty_type()));
  add_global(context, exception_globals::uncaught_count_id, size_type2());
  add_global(context, exception_globals::site_id, size_type2());
  add_global(context, exception_globals::terminate_reason_id, size_type2());

  const type2tc void_fn = code_type2tc(
    std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false);
  add_extern_function(context, exception_globals::push_handled_id, void_fn);
  add_extern_function(context, exception_globals::pop_handled_id, void_fn);
  add_extern_function(context, exception_globals::rethrow_current_id, void_fn);
}
