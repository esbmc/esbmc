#include <ac_config.h>

#include <esbmc/esbmc_parseoptions.h>
#include <goto-programs/contracts/contracts.h>
#include <util/irep/irep.h>
#include <util/symtab/symbol.h>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

// The functions \p entry reaches by direct calls, or nullopt when an indirect
// call leaves that set unknown.
static std::optional<std::set<irep_idt>>
called_from(const goto_functionst &goto_functions, const irep_idt &entry)
{
  std::set<irep_idt> seen{entry};
  std::vector<irep_idt> work{entry};
  while (!work.empty())
  {
    const irep_idt f = work.back();
    work.pop_back();
    auto it = goto_functions.function_map.find(f);
    if (it == goto_functions.function_map.end() || !it->second.body_available)
      continue;
    forall_goto_program_instructions (i, it->second.body)
    {
      if (!i->is_function_call())
        continue;
      const expr2tc &callee = to_code_function_call2t(i->code).function;
      if (!is_symbol2t(callee))
        return std::nullopt;
      if (seen.insert(to_symbol2t(callee).thename).second)
        work.push_back(to_symbol2t(callee).thename);
    }
  }
  return seen;
}

// Process function contracts if enabled
bool esbmc_parseoptionst::process_function_contracts(
  goto_functionst &goto_functions,
  bool has_replace,
  bool has_enforce,
  bool has_enforce_all,
  bool has_replace_all)
{
  namespacet ns(context);
  code_contractst contracts(goto_functions, context, ns);

  // Reference to context for use in lambda
  contextt &ctx = context;

  // Lambda function to collect all functions with contracts
  // This includes functions with:
  // 1. Explicit contract clauses (__ESBMC_requires, __ESBMC_ensures,
  // __ESBMC_assigns)
  // 2. __attribute__((annotate("__ESBMC_contract"))) annotation
  auto collect_functions_with_contracts =
    [&contracts, &goto_functions, &ctx]() {
      std::set<std::string> result;
      forall_goto_functions (it, goto_functions)
      {
        if (!it->second.body_available)
          continue;

        std::string func_name = id2string(it->first);

        // Use is_compiler_generated (which correctly handles C++ USR IDs like
        // "c:@F@fst#*1I#") instead of a raw '#' string filter, which would
        // incorrectly skip all C++ functions with parameters.
        if (contracts.is_compiler_generated(func_name))
          continue;

        // Check for explicit contract clauses in function body
        if (contracts.has_contracts(it->second.body))
        {
          result.insert(func_name);
          continue;
        }

        // Check for __attribute__((annotate("__ESBMC_contract"))) annotation
        symbolt *func_sym = ctx.find_symbol(it->first);
        if (func_sym && contracts.is_annotated_contract_function(*func_sym))
        {
          result.insert(func_name);
        }
      }
      return result;
    };

  // Lambda to collect ONLY functions with __ESBMC_contract annotation
  auto collect_annotated_contract_functions =
    [&contracts, &goto_functions, &ctx]() {
      std::set<std::string> result;
      forall_goto_functions (it, goto_functions)
      {
        if (!it->second.body_available)
          continue;
        std::string func_name = id2string(it->first);
        if (contracts.is_compiler_generated(func_name))
          continue;
        symbolt *func_sym = ctx.find_symbol(it->first);
        if (func_sym && contracts.is_annotated_contract_function(*func_sym))
          result.insert(func_name);
      }
      return result;
    };

  // Lambda function to process function list (handles "*" wildcard).
  // "*" discards any name spelled alongside it: the wildcard resolves to full
  // symbol IDs while the user spells short names, so comparing the two would
  // reject every legitimate spelling. A misspelling next to "*" is therefore
  // not diagnosed.
  auto process_function_list = [&collect_functions_with_contracts](
                                 const std::list<std::string> &func_list) {
    std::set<std::string> result;
    for (const auto &func : func_list)
    {
      if (func == "*")
      {
        // "*" means all functions with contracts
        return collect_functions_with_contracts();
      }
      result.insert(func);
    }
    return result;
  };

  // Reject a name no pass can act on, and treat selecting nothing at all as an
  // error too. The reason comes from code_contractst::diagnose_contract_target,
  // which is where both passes' eligibility rules live, so this cannot drift
  // from what they will do -- and it is asked per option, because the two rules
  // genuinely differ (a C++ id with parameters satisfies enforce and not
  // replace). \p targets is what the user named, or what "*" or a bulk flag
  // selected.
  auto check = [&contracts](
                 const char *opt,
                 const std::set<std::string> &targets,
                 bool for_replace,
                 const char *nothing_selected) {
    if (targets.empty())
    {
      log_error("--{}: {}", opt, nothing_selected);
      return true;
    }

    bool failed = false;
    for (const auto &name : targets)
    {
      std::string reason =
        contracts.diagnose_contract_target(name, for_replace);
      if (reason.empty())
        continue;
      log_error(
        "--{}: cannot use '{}': {}{}",
        opt,
        name,
        reason,
        name.find(',') != std::string::npos
          ? " (names are not comma-separated; repeat the flag once per "
            "function, or use \"*\")"
          : "");
      failed = true;
    }
    return failed;
  };

  // Resolve every requested list first and validate all of them before any
  // pass runs. enforce_contracts rewrites the functions it acts on into
  // wrappers that carry no contract, so a check made afterwards would call a
  // name that was used unusable, and would reject
  // `--enforce-contract f --replace-call-with-contract "*"`, which is how four
  // existing tests enforce one function and abstract the rest.
  std::set<std::string> to_enforce;
  std::set<std::string> to_replace;
  std::set<std::string> annotated;

  if (has_enforce)
    to_enforce = process_function_list(cmdline.get_values("enforce-contract"));
  if (has_replace)
    to_replace =
      process_function_list(cmdline.get_values("replace-call-with-contract"));
  if (has_enforce_all || has_replace_all)
    annotated = collect_annotated_contract_functions();

  static const char *const no_contract =
    "no function with a contract to act on";
  static const char *const no_annotation =
    "no function carries the __ESBMC_contract annotation";

  bool failed = false;
  if (has_enforce)
    failed |= check("enforce-contract", to_enforce, false, no_contract);
  if (has_replace)
    failed |=
      check("replace-call-with-contract", to_replace, true, no_contract);
  if (has_enforce_all)
    failed |= check("enforce-all-contracts", annotated, false, no_annotation);
  if (has_replace_all)
    failed |= check("replace-all-contracts", annotated, true, no_annotation);

  if (failed)
    return true;

  // Pass --function entry point so the enforce wrapper allocates fresh backing
  // storage for pointer params (harness receives nil args).
  const std::string entry_function =
    cmdline.isset("function") ? cmdline.getval("function") : "";

  // Enforce checks a function where it is called, so one the entry point never
  // calls is checked nowhere and the run verifies vacuously. Resolved before
  // the pass, which renames the body each name refers to.
  std::map<std::string, irep_idt> enforce_ids;
  for (const auto *names : {&to_enforce, &annotated})
    for (const auto &name : *names)
      if (const symbolt *sym = contracts.find_function_symbol(name))
        enforce_ids.emplace(name, sym->id);
  const symbolt *entry_sym = contracts.find_function_symbol(
    entry_function.empty() ? "main" : entry_function);

  // Assigns compliance check is always enabled: without it, functions can lie
  // about their assigns clause, causing false VERIFICATION SUCCESSFUL.
  if (has_enforce)
    log_status(
      "Enforcing contracts for {} function(s)",
      contracts.enforce_contracts(to_enforce, entry_function, true).size());

  if (has_replace)
    contracts.replace_calls(to_replace);

  if (has_enforce_all)
    log_status(
      "Enforcing annotated contracts for {} function(s)",
      contracts.enforce_contracts(annotated, entry_function, true).size());

  if (has_replace_all)
    contracts.replace_calls(annotated);

  if (entry_sym != nullptr)
  {
    const auto reached = called_from(goto_functions, entry_sym->id);
    for (const auto &[name, id] : enforce_ids)
      if (reached && !reached->contains(id))
        log_warning(
          "--enforce-contract: '{}' is never called from '{}', so its "
          "contract is checked nowhere and this run verifies it vacuously; "
          "add --function {} to check it on its own",
          name,
          entry_sym->name,
          name);
  }

  contracts.remove_inactive_clauses();
  return false;
}
