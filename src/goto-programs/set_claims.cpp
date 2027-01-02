#include <goto-programs/set_claims.h>
#include <goto-programs/property_verdict.h>
#include <util/base/i2string.h>

void convert_claims(
  const std::list<std::string> &claims,
  std::set<unsigned> &unsigned_claims)
{
  for (const auto &claim : claims)
    unsigned_claims.insert(atoi(claim.c_str()));
}

void set_claims(
  goto_programt &goto_program,
  const std::set<unsigned> &claims,
  unsigned &count)
{
  const auto is_copy = [](const goto_programt::instructiont &i) {
    return i.inductive_step_instruction && i.restates;
  };
  // What the selected claims restate.
  std::set<const goto_programt::instructiont *> selected;
  for (auto &instruction : goto_program.instructions)
  {
    if (instruction.is_assert() && !is_copy(instruction))
    {
      count++;

      if (!claims.contains(count))
      {
        const std::string description =
          id2string(instruction.location.comment());
        goto_functionst::unselected_claims.emplace(
          property_key(instruction, description),
          property_resultt{
            property_verdictt::NotChecked,
            "",
            property_location(instruction, description)});
        instruction.make_skip();
      }
      else
        selected.insert(instruction.restates);
    }
  }

  // The inductive step assumes what its copies of the claims state, so they go
  // with the claims. A copied call may end the run where its claim fails, and
  // that claim may be one that is not selected.
  for (auto &instruction : goto_program.instructions)
    if (
      is_copy(instruction) &&
      (!instruction.is_assert() || !selected.contains(instruction.restates)))
      instruction.make_skip();
}

void set_claims(
  goto_programt &goto_program,
  const std::list<std::string> &claims)
{
  std::set<unsigned> unsigned_claims;

  convert_claims(claims, unsigned_claims);

  if (unsigned_claims.empty())
    return;

  unsigned count = 0;

  set_claims(goto_program, unsigned_claims, count);

  unsigned largest = *(--unsigned_claims.end());

  if (count < largest)
    throw "claim " + i2string(largest) + " not found";
}

void set_claims(
  goto_functionst &goto_functions,
  const std::list<std::string> &claims)
{
  std::set<unsigned> unsigned_claims;
  convert_claims(claims, unsigned_claims);

  if (unsigned_claims.empty())
    return;

  unsigned count = 0;
  for (auto &it : goto_functions.function_map)
  {
    if (!it.second.body.empty())
      set_claims(it.second.body, unsigned_claims, count);
  }

  unsigned largest = *(--unsigned_claims.end());

  if (count < largest)
    throw "claim " + i2string(largest) + " not found";
}
