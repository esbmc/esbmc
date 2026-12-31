#ifndef ESBMC_RUST_FRONTEND_H
#define ESBMC_RUST_FRONTEND_H

#include <util/lang/language.h>

class rust_languaget : public languaget
{
public:
  bool parse(const std::string &path) override;
  bool typecheck(contextt &context, const std::string &module) override;
  void show_parse(std::ostream &out) override;
  std::string id() const override
  {
    return "rust";
  }
  languaget *new_language() const override
  {
    return new rust_languaget;
  }

private:
  std::string source;
};

#endif
