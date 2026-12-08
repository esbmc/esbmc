#include <goto-programs/mark_decl_as_non_det.h>
#include <util/base/prefix.h>
#include <util/irep/migrate.h>
#include <irep2/irep2_utils.h>
bool mark_decl_as_non_det::runOnFunction(
  std::pair<const irep_idt, goto_functiont> &F)
{
  if (!F.second.body_available)
    return false; // Didn't changed anything

  for (auto it = F.second.body.instructions.begin();
       it != F.second.body.instructions.end();
       it++)
  {
    if (!it->is_decl())
      continue;

    auto decl = to_code_decl2t(it->code);
    symbolt *s = context.find_symbol(decl.value);

    // find_symbol should always work here
    assert(s);
    // Global variables and function declaration shouldn't reach here
    assert(!s->static_lifetime || !is_code_type(migrate_symbol_type(*s)));

    // Explicit initialization of return_values is not needed as it will always
    // be later initialized (e.g. return_value$foo = FOO()).
    //
    // Besides, this can trigger all sort of issues when dealing with
    // concurrency operational models (data-races).
    if (has_prefix(s->name, "return_value$"))
      continue;
    // Is the value initialized? A jump past the declaration skips its
    // initializer (C11 6.2.4p6).
    if (s->get_value().is_nil() || it->location.get_bool("#skipped_init"))
    {
      // Initialize it with nondet then
      expr2tc new_value =
        code_assign2tc(symbol2tc(decl.type, decl.value), gen_nondet(decl.type));

      // Due to the value set analysis, we need to split declarations and
      // assignments
      auto insert_pos = it;
      insert_pos++;
      auto t = F.second.body.instructions.insert(insert_pos, ASSIGN);
      t->location = it->location;
      // Tag this assignment: it models an uninitialised local, not a call to
      // __VERIFIER_nondet_*(), so it must not become a test-case input.
      t->location.set("#decl_nondet", true);
      t->code = new_value;
      t->function = it->function;
    }
  }

  return true;
}
