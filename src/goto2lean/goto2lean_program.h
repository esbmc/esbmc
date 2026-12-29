#ifndef ESBMC_GOTO2LEAN_PROGRAM_H
#define ESBMC_GOTO2LEAN_PROGRAM_H

#include <goto2lean/goto2lean.h>

/// Prints the entry function as a `Goto.Program`, the data type that the
/// soundness proof in src/goto2lean/lean is about, with every call inlined.
/// This file and the inliner are trusted, so each expression maps to the
/// constructor whose meaning is ESBMC's bit-vector encoding of it.
class goto2lean_programt : public goto2leant
{
public:
  using goto2leant::goto2leant;

  std::string translate();

private:
  std::map<irep_idt, std::size_t> index_of;
  std::vector<std::pair<irep_idt, type2tc>> vars;
  std::map<const instructiont *, std::size_t> pc_of;

  goto_programt inlined_entry() const;
  void check_call(const instructiont &i) const;

  std::string instruction(const instructiont &i);
  std::string assign(const instructiont &i);
  std::string havoc(const irep_idt &id, const type2tc &t);
  std::size_t variable(const irep_idt &id, const type2tc &t);

  std::string expr(const expr2tc &e);
  std::string literal(const BigInt &v, const type2tc &t) const;
  std::string typecast(const expr2tc &e);
  std::string comparison(const expr2tc &e);
  std::string overflow(const expr2tc &e);
  std::string overflow_neg(const expr2tc &e);
  std::string binary(const std::string &head, const expr2tc &e);
  std::string
  binary(const std::string &head, const expr2tc &a, const expr2tc &b);
  std::string type(const type2tc &t) const;
};

#endif
