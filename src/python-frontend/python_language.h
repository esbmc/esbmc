#pragma once

#include <util/lang/language.h>
#include <python-frontend/module/global_scope.h>

#include <nlohmann/json.hpp>

#include <vector>

class python_languaget : public languaget
{
public:
  /** @brief Registers the bundled parser scripts with file_operations. */
  static void register_bundled();

  /** @brief Runs @p program in CPython, its nondet calls returning the
   *         `witness` list in @p values_file.
   *
   * The program's current directory is @p work_dir. @p report receives what
   * happened, for the user.
   * @return whether the program ended with the exception that @p claim, the
   *         comment of a violated property, stands for. */
  static bool replay(
    const std::string &claim,
    const std::string &program,
    const std::string &values_file,
    const std::string &work_dir,
    std::string &report);

  bool parse(const std::string &path) override;

  bool final(contextt &context) override;

  bool typecheck(contextt &context, const std::string &module) override;

  std::string id() const override
  {
    return "python";
  }

  void show_parse(std::ostream &out) override;

  languaget *new_language() const override
  {
    return new python_languaget;
  }

private:
  std::string ast_output_dir;
  nlohmann::json ast;
  /// Additional positional Python files passed on the command line, beyond
  /// the first (github #6211). Each entry is a fully parsed and annotated
  /// module AST, merged into the same program by python_converter.
  std::vector<nlohmann::json> extra_asts;
  global_scope global_scope_;
};

languaget *new_python_language();
