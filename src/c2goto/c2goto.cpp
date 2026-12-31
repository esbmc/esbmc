#include <c2goto/cprover_library.h>
#include <cstdlib>
#include <fstream>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/write_goto_binary.h>
#include <langapi/language_ui.h>
#include <langapi/mode.h>
#include <util/config/cmdline.h>
#include <util/config/config.h>
#include <irep2/irep2.h>
#include <util/config/parseoptions.h>
#include <stdlib.h>

const struct group_opt_templ c2goto_options[] = {
  {"Basic Usage",
   {{"input-file",
     boost::program_options::value<std::vector<std::string>>()->value_name(
       "file.c ..."),
     "source file names"}}},
  {"Options",
   {
     {"16", nullptr, "set width of machine word (default is 64)"},
     {"32", nullptr, "set width of machine word (default is 64)"},
     {"64", nullptr, "set width of machine word (default is 64)"},
     {"cheri",
      boost::program_options::value<std::string>()->value_name("mode"),
      "enable CHERI-C mode (default is off)"},
     {"cheri-uncompressed",
      nullptr,
      "use full CHERI capabilites instead of the concentrate format"},
     {"fixedbv", nullptr, "encode floating-point as fixed bit-vectors"},
     {"floatbv",
      nullptr,
      "encode floating-point using the SMT floating-point theory (default)"},
     {"output",
      boost::program_options::value<std::string>()->value_name("<filename>"),
      "output VCCs in SMT lib format to given file"},
     {"include,I",
      boost::program_options::value<std::vector<std::string>>()->value_name(
        "path"),
      "set include path"},
     {"nostdinc", nullptr, "do not include from standard system paths"},
     {"idirafter",
      boost::program_options::value<std::vector<std::string>>()->value_name(
        "path"),
      "append system include path to search after system headers"},
     {"define,D",
      boost::program_options::value<std::vector<std::string>>()->value_name(
        "macro"),
      "define preprocessor macro"},
     {"sysroot",
      boost::program_options::value<std::string>()->value_name("<path>"),
      "set the sysroot for the frontend"},
     {"verbosity",
      boost::program_options::value<std::vector<std::string>>(),
      "Verbosity of log output, can be given multiple times. Parameter is "
      "either a decimal N or 'module:N' to set the log-level of debug messages "
      "of the module to N; without module, it sets the global log-level"},
   }},
  {"end", {{"", nullptr, "end of options"}}},
  {"Hidden Options", {{"", nullptr, ""}}}};

class c2goto_parseopt : public parseoptions_baset, public language_uit
{
public:
  c2goto_parseopt(int argc, const char **argv)
    : parseoptions_baset(c2goto_options, argc, argv)
  {
  }

  int doit() override
  {
    goto_functionst goto_functions;

    if (config.set(cmdline))
      return 1;
    config.options.cmdline(cmdline);
    config.options.set_option("building-c-library", true);
    set_verbosity_msg(VerbosityLevel::Result);

    if (!cmdline.isset("output"))
    {
      log_error("Must set output file");
      return 1;
    }

    /* The model sources are named by their VFS paths, so they have to be in the
     * registry before anything tries to open one. */
    register_bundled_libc();

    if (parse(cmdline))
      return 1;
    if (typecheck())
      return 1;

    std::ofstream out(
      cmdline.getval("output"), std::ios::out | std::ios::binary);

    if (write_goto_binary(out, context, goto_functions))
    {
      log_error("Failed to write C library to binary obj");
      return 1;
    }

    return 0;
  }
};

int main(int argc, const char **argv)
{
  // Disable config loading because it interferes with C2GOTO program.
  char env[] = "ESBMC_CONFIG_FILE=";
  putenv(env);
  c2goto_parseopt parseopt(argc, argv);
  return parseopt.main();
}

const mode_table_et mode_table[] = {
  LANGAPI_MODE_CLANG_C,
  LANGAPI_MODE_CLANG_CPP,
  LANGAPI_MODE_END};
