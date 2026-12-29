#pragma once

#include <goto-programs/goto_functions.h>
#include <llm/llm_client.h>
#include <util/config/cmdline.h>
#include <util/config/options.h>
#include <util/symtab/context.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

/// The client --llm-command and --llm-timeout describe.
std::unique_ptr<llm::clientt> llm_cli_client(const cmdlinet &cmdline);

/// --llm-pdr-cti: ask @p client for lemmas excluding a counterexample to
/// induction of PDR, over the state names in @p scope. @p program is the
/// code PDR checks, @p feedback what became of the last answer.
std::vector<std::pair<std::string, expr2tc>> llm_propose_cti_lemmas(
  llm::clientt &client,
  const std::string &program,
  const std::map<std::string, expr2tc> &scope,
  const std::string &cti,
  const std::string &feedback,
  const namespacet &ns);

/// The function bodies a model is shown, as llm_synthesise_loop_invariants
/// renders them.
std::string
llm_render_program(const goto_functionst &goto_functions, const namespacet &ns);

/// --llm-invariants: ask a language model for loop invariants with
/// chain-of-thought prompting, as Pirzada et al. do ("LLM-Generated Invariants
/// for Bounded Model Checking Without Loop Unrolling", ASE 2024), and refine
/// them counterexample-guided, which that work does not.
///
/// Each round renders the program for @p client, parses the invariants it
/// answers, and checks them with the loop-invariant havoc schema in a quiet
/// BMC run on a copy of the program. Conjuncts whose base case or inductive
/// step fails are dropped until the rest are inductive (Houdini); the failures
/// and any assertion they still leave unproved go back to the model for the
/// next round, at most @p max_rounds rounds. The survivors are attached as
/// synthesised LOOP_INVARIANT markers, which the caller's goto_loop_invariant
/// checks again, so a wrong answer can never fake a proof. A conjunct the
/// check could not vouch for is dropped, since one that fails in the caller's
/// run makes it report FAILED. With @p strict, for callers that assume the
/// survivors instead, a check that had to cut a loop or a recursion refutes
/// every conjunct.
void llm_synthesise_loop_invariants(
  goto_functionst &goto_functions,
  contextt &context,
  const optionst &options,
  llm::clientt &client,
  unsigned max_rounds,
  bool use_frame_rule,
  bool strict = false);
