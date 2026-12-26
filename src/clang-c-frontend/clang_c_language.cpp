#include <util/base/compiler_defs.h>
#include <clang-c-frontend/clang_c_adjust_irep2.h>
CC_DIAGNOSTIC_PUSH()
CC_DIAGNOSTIC_IGNORE_LLVM_CHECKS()
#include <clang/Basic/TargetInfo.h>
#include <clang/Basic/Version.inc>
#include <clang/AST/StmtCXX.h>
#include <clang/Frontend/ASTUnit.h>
#include <clang/Lex/Lexer.h>
CC_DIAGNOSTIC_POP()

#include <AST/build_ast.h>
#include <clang-c-frontend/c_preprocess.h>
#include <boost/filesystem.hpp>
#include <climits>
#include <cstdio>
#include <cstring>
#include <c2goto/cprover_library.h>
#include <clang-c-frontend/clang_c_adjust.h>
#include <clang-c-frontend/clang_c_convert.h>
#include <clang-c-frontend/clang_c_language.h>
#include <clang-c-frontend/clang_c_main.h>
#include <set>
#include <sstream>
#include <util/lang/c_link.h>

#include <util/base/filesystem.h>
#include <clang-c-frontend/nested_func_transform.h>
#include <clang-c-frontend/clang_c_lexer.h>
#include <util/base/yaml_parser.h>

#include <ac_config.h>

clang_c_languaget::~clang_c_languaget() = default;

languaget *new_clang_c_language()
{
  return new clang_c_languaget;
}

clang_c_languaget::clang_c_languaget() = default;

void clang_c_languaget::build_include_args(
  std::vector<std::string> &compiler_args)
{
  if (config.options.get_bool_option("nostdinc"))
  {
    compiler_args.push_back("-nostdinc");
    compiler_args.push_back("-ibuiltininc");
  }

  for (auto const &inc : config.ansi_c.include_paths)
    compiler_args.push_back("-I" + inc);

  const std::string *libc_headers = internal_libc_header_dir();
  if (libc_headers)
  {
    compiler_args.push_back("-isystem");
    compiler_args.push_back(*libc_headers);
    compiler_args.push_back("-Wno-implicit-function-declaration");
  }

  compiler_args.push_back("-resource-dir");
  compiler_args.push_back(clang_resource_dir());

  for (const auto &dir : config.ansi_c.idirafter_paths)
  {
    compiler_args.push_back("-idirafter");
    compiler_args.push_back(dir);
  }
}

/* clang predefines the target's byte order, which --big-endian or
 * --little-endian may have replaced. */
static void add_byte_order_macros(std::vector<std::string> &compiler_args)
{
  if (!config.ansi_c.endianess_overrides_target())
    return;
  const bool big = config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
  compiler_args.emplace_back("-U__BYTE_ORDER__");
  compiler_args.emplace_back(
    big ? "-D__BYTE_ORDER__=__ORDER_BIG_ENDIAN__"
        : "-D__BYTE_ORDER__=__ORDER_LITTLE_ENDIAN__");
  compiler_args.emplace_back(big ? "-U__LITTLE_ENDIAN__" : "-U__BIG_ENDIAN__");
  compiler_args.emplace_back(
    big ? "-D__BIG_ENDIAN__=1" : "-D__LITTLE_ENDIAN__=1");
}

/// The SDK found at build time. A released macOS binary runs on machines that
/// keep it elsewhere, so there ask xcrun, whose own error names the remedy.
static const std::string &default_sysroot()
{
  static const std::string sysroot = [] {
    std::string path = ESBMC_C2GOTO_SYSROOT;
#ifdef __APPLE__
    if (boost::filesystem::is_directory(path))
      return path;
    if (FILE *out = popen("xcrun --sdk macosx --show-sdk-path", "r"))
    {
      char line[PATH_MAX];
      if (fgets(line, sizeof(line), out))
        path.assign(line, strcspn(line, "\n"));
      pclose(out);
    }
#endif
    return path;
  }();
  return sysroot;
}

void clang_c_languaget::build_compiler_args(
  std::vector<std::string> &compiler_args)
{
  // Append mode arg
  switch (config.ansi_c.word_size)
  {
  case 16:
  case 32:
  case 64:
    compiler_args.emplace_back("-m" + std::to_string(config.ansi_c.word_size));
    break;

  default:
    log_error("Unknown word size: {}\n", config.ansi_c.word_size);
    abort();
  }

  if (config.options.get_bool_option("deadlock-check"))
  {
    compiler_args.emplace_back("-Dpthread_join=pthread_join_switch");
    compiler_args.emplace_back("-Dpthread_mutex_lock=pthread_mutex_lock_check");
    compiler_args.emplace_back(
      "-Dpthread_mutex_unlock=pthread_mutex_unlock_check");
    compiler_args.emplace_back("-Dpthread_cond_wait=pthread_cond_wait_check");
    compiler_args.emplace_back("-Dsem_wait=sem_wait_check");
    // Only the blocking acquisitions need renaming: pthread_rwlock_unlock's
    // waiter release is inert when nothing registered a waiter.
    compiler_args.emplace_back(
      "-Dpthread_rwlock_rdlock=pthread_rwlock_rdlock_check");
    compiler_args.emplace_back(
      "-Dpthread_rwlock_wrlock=pthread_rwlock_wrlock_check");
    compiler_args.emplace_back(
      "-Dpthread_barrier_wait=pthread_barrier_wait_check");
    compiler_args.emplace_back("-Dpthread_spin_lock=pthread_spin_lock_check");
  }
  else if (config.options.get_bool_option("lock-order-check"))
  {
    compiler_args.emplace_back("-Dpthread_join=pthread_join_noswitch");
    compiler_args.emplace_back(
      "-Dpthread_mutex_lock=pthread_mutex_lock_nocheck");
    compiler_args.emplace_back(
      "-Dpthread_mutex_unlock=pthread_mutex_unlock_nocheck");
    compiler_args.emplace_back("-Dpthread_cond_wait=pthread_cond_wait_nocheck");
    compiler_args.emplace_back(
      "-Dpthread_mutex_destroy=pthread_mutex_destroy_check");
    compiler_args.emplace_back("-Dsem_wait=sem_wait_nocheck");
  }
  else
  {
    compiler_args.emplace_back("-Dpthread_join=pthread_join_noswitch");
    compiler_args.emplace_back(
      "-Dpthread_mutex_lock=pthread_mutex_lock_noassert");
    compiler_args.emplace_back(
      "-Dpthread_mutex_unlock=pthread_mutex_unlock_noassert");
    compiler_args.emplace_back("-Dpthread_cond_wait=pthread_cond_wait_nocheck");
    compiler_args.emplace_back("-Dsem_wait=sem_wait_nocheck");
  }

  for (auto const &def : config.ansi_c.defines)
    compiler_args.push_back("-D" + def);

  if (messaget::state.target("clang", VerbosityLevel::Debug))
    compiler_args.emplace_back("-v");

  compiler_args.emplace_back("-target");
  compiler_args.emplace_back(config.ansi_c.target.to_string());

  add_byte_order_macros(compiler_args);

  std::string sysroot;

  if (config.ansi_c.cheri)
  {
    bool is_purecap = config.ansi_c.cheri == configt::ansi_ct::CHERI_PURECAP;
    compiler_args.emplace_back(
      "-cheri=" + std::to_string(config.ansi_c.capability_width()));
    compiler_args.emplace_back("-cheri-bounds=subobject-safe");

    if (config.ansi_c.target.is_riscv()) /* unused as of yet: arch is mips64el
                                          */
    {
      compiler_args.emplace_back("-march=rv64imafdcxcheri");
      compiler_args.emplace_back(
        std::string("-mabi=") + (is_purecap ? "l64pc128d" : "lp64d"));
    }
    else if (config.ansi_c.target.arch == "aarch64c")
    {
      /* for morello-llvm 11.0.0 from
       * https://git.morello-project.org/morello/llvm-project.git
       * 94e1dbacf1d854b48386ec2c07a35e0694d626e2
       */
      std::string march = "-march=morello";
      if (is_purecap)
      {
        march += "+c64";
        compiler_args.emplace_back("-mabi=purecap");
      }
      compiler_args.emplace_back(std::move(march));
      compiler_args.emplace_back("-D__ESBMC_CHERI_MORELLO__");
    }
    else if (is_purecap)
      compiler_args.emplace_back("-mabi=purecap");

    compiler_args.emplace_back(
      "-D__ESBMC_CHERI__=" + std::to_string(config.ansi_c.capability_width()));
    compiler_args.emplace_back(
      "-D__builtin_cheri_length_get(p)=__esbmc_cheri_length_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_bounds_set(p,n)=__esbmc_cheri_bounds_set(p,n)");

    /* DEMO */
    compiler_args.emplace_back(
      "-D__builtin_cheri_base_get(p)=__esbmc_cheri_base_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_top_get(p)=__esbmc_cheri_top_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_perms_get(p)=__esbmc_cheri_perms_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_type_get(p)=__esbmc_cheri_type_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_flags_get(p)=__esbmc_cheri_flags_get(p)");
    compiler_args.emplace_back(
      "-D__builtin_cheri_sealed_get(p)=__esbmc_cheri_sealed_get(p)");

    /* TODO: DEMO */
    compiler_args.emplace_back("-D__builtin_cheri_tag_get(p)=1");

    switch (config.ansi_c.cheri)
    {
    case configt::ansi_ct::CHERI_OFF:
      break;
    case configt::ansi_ct::CHERI_HYBRID:
#ifdef ESBMC_CHERI_HYBRID_SYSROOT
      sysroot = ESBMC_CHERI_HYBRID_SYSROOT;
#endif
      break;
    case configt::ansi_ct::CHERI_PURECAP:
#ifdef ESBMC_CHERI_PURECAP_SYSROOT
      sysroot = ESBMC_CHERI_PURECAP_SYSROOT;
#endif
      break;
    }
  }

  config.options.get_option("sysroot", sysroot);
  if (!sysroot.empty())
    compiler_args.push_back("--sysroot=" + sysroot);
  else
    compiler_args.push_back("--sysroot=" + default_sysroot());

  for (const auto &inc : config.ansi_c.include_files)
  {
    compiler_args.push_back("-include");
    compiler_args.push_back(inc);
  }

  for (auto const &inc : config.ansi_c.forces)
    compiler_args.push_back("-f" + inc);

  for (auto const &inc : config.ansi_c.warnings)
    compiler_args.push_back("-W" + inc);

  // Lets a source tree tell an ESBMC run from an ordinary compile, and gates
  // include/esbmc.h so including it anywhere else is an error rather than a
  // pile of undefined intrinsics (#4610).
  compiler_args.emplace_back("-D__ESBMC_execution");

  // Ignore ctype defined by the system
  compiler_args.emplace_back("-D__NO_CTYPE");

  if (config.ansi_c.target.is_macos())
  {
    compiler_args.push_back("-D_EXTERNALIZE_CTYPE_INLINES_");
    compiler_args.push_back("-D_DONT_USE_CTYPE_INLINE_");
    compiler_args.push_back("-D_SECURE__STRING_H_");
    compiler_args.push_back("-U__BLOCKS__");
    compiler_args.push_back("-Wno-nullability-completeness");
    compiler_args.push_back("-Wno-deprecated-register");
    /*
     * The float ABI on macOS is 'softfp', but for AArch64 clang defaults
     * to armv4t in 32-bit mode and the default for that is the incompatible
     * 'soft': the system's <fenv.h> won't work.
     */
    if (config.ansi_c.target.is_arm() && config.ansi_c.word_size == 32)
    {
      compiler_args.emplace_back("-arch");
      compiler_args.emplace_back("armv6");
      compiler_args.push_back("-mfloat-abi=softfp");
    }
  }

  if (config.ansi_c.target.is_windows_abi())
  {
    compiler_args.push_back("-D_INC_TIME_INL");
    compiler_args.push_back("-D__CRT__NO_INLINE");
    compiler_args.push_back("-D_USE_MATH_DEFINES");
    compiler_args.push_back("-Wno-implicit-function-declaration");
  }

  if (config.options.get_bool_option("sv-comp"))
  {
    compiler_args.push_back("-D__ESBMC_SVCOMP");
    // No longer show compiler warnings for SV-COMP
    compiler_args.push_back("-w");
    compiler_args.push_back("-Wno-incompatible-function-pointer-types");
  }

  // Increase maximum bracket depth
  compiler_args.push_back("-fbracket-depth=1024");

  // Suppress -Wunknown-attributes: GCC-preprocessed files carry a bunch of
  // __leaf__ etc. attributes that we don't care about
  compiler_args.emplace_back("-Wno-unknown-attributes");

  // Suppress incompatible-pointer-types universally; became a hard error in
  // LLVM 22 and trips on system headers across all platforms.
  compiler_args.emplace_back("-Wno-incompatible-pointer-types");

  // Likewise int-conversion, which clang 15+ promotes to a hard error while GCC
  // still accepts it: preprocessed kernel/CIL sources write sentinel pointers
  // as integer constants (0xffffffffffffffffUL), so erroring out rejects input
  // a mainstream toolchain compiles. ESBMC models the conversion in its
  // typecast logic, so downgrading the diagnostic does not affect semantics.
  compiler_args.emplace_back("-Wno-int-conversion");

  // AArch64 caps _BitInt at 128 bits; lift it to x86-64's limit, which the
  // Python models need (#13297).
  compiler_args.emplace_back("-Xclang");
  compiler_args.emplace_back("-fexperimental-max-bitint-width=8388608");

  /* put custom options at the end of the cmdline such that they can override
   * whatever defaults we put in before. */
  compiler_args.insert(
    compiler_args.end(),
    config.ansi_c.frontend_opts.begin(),
    config.ansi_c.frontend_opts.end());

  // Option to avoid creating a linking command
  compiler_args.emplace_back("-fsyntax-only");
}

void clang_c_languaget::force_file_type(std::vector<std::string> &compiler_args)
{
  // Force clang see all files as .c
  // This forces the preprocessor to be called even in preprocessed files
  // which allow us to perform transformations using -D
  compiler_args.push_back("-x");
  compiler_args.push_back("c");

  // C language standard
  assert(config.language.lid == language_idt::C);
  const std::string &cstd = config.language.std;
  if (!cstd.empty())
    compiler_args.emplace_back("-std=" + cstd);
}

// Writes the injected source to a temp file and returns it.
static std::optional<file_operations::tmp_file>
write_witness_tmp(const std::string &content)
{
  auto tmp = file_operations::create_tmp_file("esbmc-witness.%%%%-%%%%.c");
  if (!tmp.file())
    return std::nullopt;
  if (
    std::fwrite(content.c_str(), 1, content.size(), tmp.file()) !=
      content.size() ||
    std::fflush(tmp.file()) != 0)
    return std::nullopt;
  return tmp;
}

// Clang returns no unit, rather than one with errors, when it cannot set up the
// compilation (e.g. an unknown target triple); its diagnostic is already out.
static bool ast_failed(const std::unique_ptr<clang::ASTUnit> &unit)
{
  return !unit || unit->getDiagnostics().hasErrorOccurred();
}

static unsigned bitint_max_align(const clang::TargetInfo &target)
{
#if CLANG_VERSION_MAJOR >= 19
  return target.getBitIntMaxAlign();
#else
  // Before clang 19, _BitInt alignment was capped at that of long long.
  return target.getLongLongAlign();
#endif
}

/// Takes the alignments the data model cannot express from clang's target.
static void adopt_target_layout(const clang::TargetInfo &target)
{
  config.ansi_c.long_long_align = target.getLongLongAlign() / 8;
  config.ansi_c.double_align = target.getDoubleAlign() / 8;
  config.ansi_c.long_double_align = target.getLongDoubleAlign() / 8;
  // Where long double is double (AArch64 Darwin, Windows), the data model's
  // 128 bits would lay it out wider than clang does; other formats keep it.
  if (&target.getLongDoubleFormat() == &llvm::APFloat::IEEEdouble())
    config.ansi_c.long_double_width = target.getLongDoubleWidth();
  config.ansi_c.bitint_max_align = bitint_max_align(target) / 8;
  // Mirrors clang's Itanium record layout; Windows targets may lay records
  // out as ms_struct, where the bit-field's type does count.
  config.ansi_c.unnamed_bitfield_aligns =
    target.useZeroLengthBitfieldAlignment() || target.getTriple().isOSWindows();
}

static bool is_parsed_constraint(const waypoint &wp)
{
  return wp.type == waypoint::function_return ||
         wp.format == "ext_c_expression" || wp.format == "acsl_expression";
}

static void parse_witness_constraints(std::vector<waypoint> &waypoints)
{
  clang_c_lexert lexer;
  for (auto &wp : waypoints)
  {
    if (!is_parsed_constraint(wp))
      continue;
    expr2tc e = lexer.parse_expr(wp.value);
    if (!e)
    {
      log_error(
        "witness: could not parse constraint '{}'; witness is invalid",
        wp.value);
      abort();
    }
    wp.parsed_cond.expr = e;
    wp.parsed_cond.valid = true;
  }
}

static const clang::Stmt *
witness_terminal_statement(const clang::Stmt *statement)
{
  while (true)
  {
    if (const auto *branch = llvm::dyn_cast<clang::IfStmt>(statement))
      statement = branch->getElse() ? branch->getElse() : branch->getThen();
    else if (const auto *loop = llvm::dyn_cast<clang::WhileStmt>(statement))
      statement = loop->getBody();
    else if (const auto *loop = llvm::dyn_cast<clang::ForStmt>(statement))
      statement = loop->getBody();
    else if (
      const auto *loop = llvm::dyn_cast<clang::CXXForRangeStmt>(statement))
      statement = loop->getBody();
    else if (
      const auto *selection = llvm::dyn_cast<clang::SwitchStmt>(statement))
      statement = selection->getBody();
    else if (const auto *label = llvm::dyn_cast<clang::LabelStmt>(statement))
      statement = label->getSubStmt();
    else if (const auto *label = llvm::dyn_cast<clang::SwitchCase>(statement))
      statement = label->getSubStmt();
    else if (
      const auto *attribute = llvm::dyn_cast<clang::AttributedStmt>(statement))
      statement = attribute->getSubStmt();
    else
      break;
  }
  return statement;
}

static clang::SourceLocation witness_statement_end(
  const clang::Stmt *statement,
  const clang::SourceManager &source_manager,
  const clang::LangOptions &language)
{
  statement = witness_terminal_statement(statement);
  const auto end = statement->getEndLoc();
  if (
    end.isInvalid() || end.isMacroID() ||
    !source_manager.isWrittenInMainFile(end))
    return {};
  if (llvm::isa<clang::CompoundStmt, clang::CXXTryStmt>(statement))
    return clang::Lexer::getLocForEndOfToken(end, 0, source_manager, language);
  if (!llvm::isa<
        clang::Expr,
        clang::DeclStmt,
        clang::NullStmt,
        clang::ReturnStmt,
        clang::BreakStmt,
        clang::ContinueStmt,
        clang::GotoStmt,
        clang::IndirectGotoStmt,
        clang::DoStmt,
        clang::GCCAsmStmt>(statement))
    return {};
  clang::Token token;
  if (clang::Lexer::getRawToken(end, token, source_manager, language))
    return {};
  if (token.is(clang::tok::semi))
    return clang::Lexer::getLocForEndOfToken(end, 0, source_manager, language);
  return clang::Lexer::findLocationAfterToken(
    end, clang::tok::semi, source_manager, language, false);
}

static bool
is_witness_control_body(const clang::Stmt *statement, const clang::Stmt *parent)
{
  if (const auto *branch = llvm::dyn_cast_or_null<clang::IfStmt>(parent))
    return statement == branch->getThen() || statement == branch->getElse();
  if (const auto *loop = llvm::dyn_cast_or_null<clang::WhileStmt>(parent))
    return statement == loop->getBody();
  if (const auto *loop = llvm::dyn_cast_or_null<clang::DoStmt>(parent))
    return statement == loop->getBody();
  if (const auto *loop = llvm::dyn_cast_or_null<clang::ForStmt>(parent))
    return statement == loop->getBody();
  if (const auto *loop = llvm::dyn_cast_or_null<clang::CXXForRangeStmt>(parent))
    return statement == loop->getBody();
  return false;
}

class witness_body_locatort
{
public:
  witness_body_locatort(
    const clang::ASTContext &context,
    const std::vector<invariant> &invariants)
    : context(context), source_manager(context.getSourceManager())
  {
    for (const auto &inv : invariants)
      pending.insert(static_cast<size_t>(inv.line.to_int64()));
  }

  std::optional<std::map<size_t, size_t>> locate()
  {
    visit_declarations(context.getTranslationUnitDecl());
    if (!pending.empty())
      return std::nullopt;
    return body_ends;
  }

private:
  const clang::ASTContext &context;
  const clang::SourceManager &source_manager;
  std::set<size_t> pending;
  std::map<size_t, size_t> body_ends;

  void record_site(
    const clang::Stmt *statement,
    const clang::Stmt *parent,
    size_t line)
  {
    const auto begin = statement->getBeginLoc();
    const bool wrap = is_witness_control_body(statement, parent);
    const bool block =
      parent && llvm::isa<clang::CompoundStmt>(parent) &&
      parent->getBeginLoc().isFileID() &&
      source_manager.isWrittenInMainFile(parent->getBeginLoc());
    if (!block && !wrap)
      return;
    const auto prefix =
      source_manager.getBufferData(source_manager.getMainFileID())
        .take_front(source_manager.getFileOffset(begin));
    if (!prefix.substr(prefix.rfind('\n') + 1).trim().empty())
      return;
    const auto end = wrap ? witness_statement_end(
                              statement, source_manager, context.getLangOpts())
                          : begin;
    if (end.isInvalid())
      return;
    if (wrap)
      body_ends.emplace(line, source_manager.getFileOffset(end));
    pending.erase(line);
  }

  void visit_statement(const clang::Stmt *statement, const clang::Stmt *parent)
  {
    if (!statement || pending.empty())
      return;
    const auto begin = statement->getBeginLoc();
    if (begin.isFileID() && source_manager.isWrittenInMainFile(begin))
    {
      const size_t line = source_manager.getSpellingLineNumber(begin);
      if (
        pending.count(line) &&
        !llvm::isa<clang::LabelStmt, clang::SwitchCase, clang::AttributedStmt>(
          statement))
        record_site(statement, parent, line);
    }
    for (const auto *child : statement->children())
      visit_statement(child, statement);
  }

  void visit_declarations(const clang::DeclContext *declarations)
  {
    for (const auto *declaration : declarations->decls())
    {
      if (pending.empty())
        return;
      const auto location =
        source_manager.getExpansionLoc(declaration->getLocation());
      if (location.isValid() && !source_manager.isWrittenInMainFile(location))
        continue;
      if (
        const auto *function = llvm::dyn_cast<clang::FunctionDecl>(declaration))
        visit_statement(function->getBody(), nullptr);
      if (const auto *nested = llvm::dyn_cast<clang::DeclContext>(declaration))
        visit_declarations(nested);
    }
  }
};

static std::optional<std::map<size_t, size_t>> witness_body_ends(
  const std::string &intrinsics,
  const std::vector<std::string> &compiler_args,
  const std::vector<invariant> &invariants)
{
  auto ast = buildASTs(intrinsics, compiler_args);
  if (ast_failed(ast))
    return std::nullopt;
  return witness_body_locatort(ast->getASTContext(), invariants).locate();
}

static std::optional<file_operations::tmp_file> inject_correctness_witness(
  const std::string &intrinsics,
  const std::string &actual_path,
  const std::string &path,
  std::vector<std::string> &compiler_args,
  const std::vector<invariant> &invariants)
{
  auto body_ends = witness_body_ends(intrinsics, compiler_args, invariants);
  if (!body_ends)
  {
    log_error(
      "Cannot safely locate witness injection sites in the original AST");
    return std::nullopt;
  }
  std::string content = yaml_parser::build_injected_source(
    actual_path, path, invariants, *body_ends);
  if (content.empty())
  {
    log_error("Failed to build injected source for '{}'", path);
    return std::nullopt;
  }
  auto injected = write_witness_tmp(content);
  if (!injected)
  {
    log_error("Failed to write injected source for '{}'", path);
    return std::nullopt;
  }
  compiler_args.insert(
    compiler_args.end() - 1,
    {"-Xclang",
     "-remap-file",
     "-Xclang",
     actual_path + ";" + injected->path()});
  return injected;
}

bool clang_c_languaget::parse(const std::string &path)
{
  // preprocessing

  std::ostringstream o_preprocessed;
  if (preprocess(path, o_preprocessed))
    return true;

  // Transform GCC nested functions (if any) into standard C
  std::optional<file_operations::tmp_file> nested_transformed;
  if (config.options.get_bool_option("gcc-nested-functions"))
    nested_transformed = transform_nested_functions(path);
  const std::string &actual_path =
    nested_transformed ? nested_transformed->path() : path;

  std::vector<std::string> new_compiler_args = compiler_args("clang-tool");
  new_compiler_args.push_back(actual_path);
  std::string intrinsics = internal_additions();

  // Inject witness intrinsic calls so that Clang parses them naturally.
  // #line directives after each injection preserve original line numbers.
  std::optional<file_operations::tmp_file> witness_injected;
  std::optional<file_operations::tmp_file> correctness_injected;
  if (config.options.get_bool_option("validate-correctness-witness"))
  {
    const std::string witness_path = config.options.get_option("witness");
    auto invariants = yaml_parser::read_invariants(witness_path);
    if (!invariants.empty())
    {
      correctness_injected = inject_correctness_witness(
        intrinsics, actual_path, path, new_compiler_args, invariants);
      if (!correctness_injected)
        return true;
    }
  }
  else if (config.options.get_bool_option("validate-violation-witness"))
  {
    const std::string witness_path = config.options.get_option("witness");
    auto &waypoints = yaml_parser::get_waypoints(witness_path);
    yaml_parser::fill_columns(actual_path, waypoints);
    parse_witness_constraints(waypoints);
    std::string content =
      yaml_parser::build_violation_witness_source(actual_path, path, waypoints);
    if (!content.empty())
      witness_injected = write_witness_tmp(content);
  }
  const std::string &compile_path =
    witness_injected ? witness_injected->path() : actual_path;

  new_compiler_args.back() = compile_path;

  if (FILE *f = messaget::state.target("clang", VerbosityLevel::Debug))
  {
    fprintf(f, "clang invocation:");
    for (const std::string &s : new_compiler_args)
      fprintf(f, " '%s'", s.c_str());
    fprintf(f, "\n");
  }

  // Generate ASTUnit and add to our vector
  auto newAST = buildASTs(intrinsics, new_compiler_args);

  if (ast_failed(newAST))
    return true;

  if (!AST)
    AST = std::move(newAST);
  else
    mergeASTs(newAST, AST);

  adopt_target_layout(AST->getASTContext().getTargetInfo());
  return false;
}

void clang_c_languaget::set_language_version()
{
  const auto &ls =
    clang::LangStandard::getLangStandardForKind(AST->getLangOpts().LangStd);
#if LLVM_VERSION_MAJOR >= 19
  if (ls.isC2y())
    config.language.c_std = c_stdt::c26;
  else if (ls.isC23())
    config.language.c_std = c_stdt::c23;
#elif LLVM_VERSION_MAJOR >= 17
  if (ls.isC23())
    config.language.c_std = c_stdt::c23;
#else
  if (ls.isC2x())
    config.language.c_std = c_stdt::c23;
#endif
  else if (ls.isC17())
    config.language.c_std = c_stdt::c17;
  else if (ls.isC11())
    config.language.c_std = c_stdt::c11;
  else if (ls.isC99())
    config.language.c_std = c_stdt::c99;
  else
    config.language.c_std = c_stdt::c89;
}

bool clang_c_languaget::typecheck(contextt &context, const std::string &module)
{
  set_language_version();

  // Convert + adjust this translation unit in an isolated context, then
  // merge the fully-adjusted symbols into the shared context via c_link.
  // This keeps each TU's convert/adjust from re-walking and re-adjusting
  // symbols contributed by other frontends/TUs sharing `context` (#5309).
  contextt new_context;

  clang_c_convertert converter(new_context, AST, "C");
  if (converter.convert())
    return true;

  // Phase 6 hop-off: with --clang-c-irep2-adjust-only the IREP2-native pass
  // *replaces* clang_c_adjust rather than shadowing it, mirroring
  // --python-irep2-adjust-only. §60 shows the dispatcher's arms are one
  // strongly-coupled component, so they cannot move singly; the divergence
  // count under this flag is the metric for how much of it has moved
  // (docs/roadmap/scope-clang-c-irep2.md §66). Default off.
  const bool irep2_only =
    config.options.get_bool_option("clang-c-irep2-adjust-only");

  if (!irep2_only)
  {
    clang_c_adjust adjuster(new_context);
    if (config.options.get_bool_option("clang-c-irep2-adjust"))
      adjuster.set_irep2_owns_arms();
    if (adjuster.adjust())
      return true;
  }

  // Phase 6 C.3. Two modes, and only the second is read-only:
  // --clang-c-irep2-adjust-only skipped the legacy pass above, so this walk
  // *is* the adjust pass and writes back every value it changes -- which is why
  // the divergence count under that flag is the phase's metric, not a
  // tautology.
  // --clang-c-irep2-adjust runs both, with set_irep2_owns_arms() ceding the
  // ported arms, and there the walk only migrates every value through
  // get_value2(), which aborts on a construct migrate_expr cannot represent.
  if (irep2_only || config.options.get_bool_option("clang-c-irep2-adjust"))
  {
    clang_c_adjust_irep2 irep2_adjuster(
      new_context,
      irep2_only,
      config.options.get_bool_option("clang-c-irep2-adjust-writeback-all"));
    if (irep2_adjuster.adjust())
      return true;
  }

  return c_link(context, new_context, module);
}

void clang_c_languaget::show_parse(std::ostream &)
{
  AST->getASTContext().getTranslationUnitDecl()->dump();
}

bool clang_c_languaget::preprocess(const std::string &, std::ostream &)
{
  return false;
}

bool clang_c_languaget::final(contextt &context)
{
  add_cprover_library(context, this);
  clang_c_maint c_main(context);
  return c_main.clang_main();
}

std::string clang_c_languaget::internal_additions()
{
  std::string intrinsics =
    R"(
# 1 "esbmc_intrinsics.h" 1
void __ESBMC_assume(_Bool);
void __ESBMC_assert(_Bool, const char *);
void __ESBMC_witness_assert(_Bool, const char *);
void __ESBMC_cover(_Bool);
_Bool __ESBMC_same_object(const void *, const void *);
void __ESBMC_yield();
void __ESBMC_atomic_begin();
void __ESBMC_atomic_end();
void __ESBMC_ltl_sample();

// Explicitly initialize a new object
void __ESBMC_init_object(void*);

// pointers
__UINTPTR_TYPE__ __ESBMC_POINTER_OBJECT(const void *);
__PTRDIFF_TYPE__ __ESBMC_POINTER_OFFSET(const void *);

// malloc
__attribute__((annotate("__ESBMC_inf_size")))
extern _Bool __ESBMC_alloc[1];

__attribute__((annotate("__ESBMC_inf_size")))
extern _Bool __ESBMC_is_dynamic[1];

__attribute__((annotate("__ESBMC_inf_size")))
extern __SIZE_TYPE__ __ESBMC_alloc_size[1];

// Get object size
__SIZE_TYPE__ __ESBMC_get_object_size(const void *);

// alloca whose storage outlives the calling function, for the models
void *__ESBMC_alloca(__SIZE_TYPE__);

/* CBMC memory primitives (esbmc/esbmc#2457). Without these declarations the
 * names are implicitly declared as int-returning functions and havoc'd, so a
 * program written against CBMC verifies against nondet rather than against the
 * memory model. Bodies live in src/c2goto/library/builtin_libs.c. */
__SIZE_TYPE__ __CPROVER_POINTER_OBJECT(const void *);
__PTRDIFF_TYPE__ __CPROVER_POINTER_OFFSET(const void *);
_Bool __CPROVER_same_object(const void *, const void *);
__SIZE_TYPE__ __CPROVER_OBJECT_SIZE(const void *);
_Bool __CPROVER_DYNAMIC_OBJECT(const void *);
_Bool __CPROVER_LIVE_OBJECT(const void *);
_Bool __CPROVER_WRITEABLE_OBJECT(const void *);
_Bool __CPROVER_r_ok(const void *, __SIZE_TYPE__);
_Bool __CPROVER_w_ok(const void *, __SIZE_TYPE__);
_Bool __CPROVER_rw_ok(const void *, __SIZE_TYPE__);

// Contract predicate: indicates that a pointer points to freshly allocated memory
// Signature: __ESBMC_is_fresh(p, size)
// - p: The pointer itself, passed bare. const so that const-qualified pointer
//      params are accepted, which C++ overload resolution otherwise rejects.
// - size: Size in bytes of the memory region
// Returns: true when memory is successfully allocated (in contract enforcement mode)
// Note: Used in requires clauses to specify fresh memory allocation requirements
_Bool __ESBMC_is_fresh(const void*, __SIZE_TYPE__);

_Bool __ESBMC_is_little_endian();

extern int __ESBMC_rounding_mode;

void *__ESBMC_memset(void *, int, __SIZE_TYPE__);
void *__ESBMC_memcpy(void *, const void *, __SIZE_TYPE__);
void *__ESBMC_memmove(void *, const void *, __SIZE_TYPE__);
void *__ESBMC_memchr(const void *, int, __SIZE_TYPE__);
int __ESBMC_memcmp(const void *, const void *, __SIZE_TYPE__);

/* same semantics as memcpy(tgt, src, size) where size matches the size of the
 * types tgt and src point to. */
void __ESBMC_bitcast(void * /* tgt */, void * /* src */);

// Calls goto_symext::add_memory_leak_checks() which adds memory leak checks
// if it's enabled
void __ESBMC_memory_leak_checks();

// Forward decls for pthread main thread begin/end hooks. Because they're
// pulled in from the C library, they need to be declared prior to pulling
// them in, for type checking.
void __ESBMC_pthread_start_main_hook(void);
void __ESBMC_pthread_end_main_hook(void);

// Forward decl of the intrinsic function that calls atexit registered functions.
// We need this here or it won't be pulled from the C library
void __ESBMC_atexit_handler(void);

// Define a macro to generate overflow result structures and function declarations
#define DEFINE_ESBMC_OVERFLOW_TYPE(type)              \
  typedef struct {                                          \
    _Bool overflow;                                         \
    type result;                                            \
  } __attribute__((packed)) __ESBMC_overflow_result;          \
                                                            \
__ESBMC_overflow_result __ESBMC_overflow_result_plus(type, type);  \
__ESBMC_overflow_result __ESBMC_overflow_result_minus(type, type); \
__ESBMC_overflow_result __ESBMC_overflow_result_mult(type, type);  \
__ESBMC_overflow_result __ESBMC_overflow_result_shl(type, type);   \
__ESBMC_overflow_result __ESBMC_overflow_result_unary_minus(type);

// Forward declarations for nondeterministic types.
int nondet_int();
unsigned int nondet_uint();
long nondet_long();
unsigned long nondet_ulong();
long long nondet_longlong();
unsigned long long nondet_ulonglong();
short nondet_short();
unsigned short nondet_ushort();
char nondet_char();
unsigned char nondet_uchar();
signed char nondet_schar();
_Bool nondet_bool();
float nondet_float();
double nondet_double();

// TACAS definitions,
int __VERIFIER_nondet_int();
unsigned int __VERIFIER_nondet_uint();
long __VERIFIER_nondet_long();
unsigned long __VERIFIER_nondet_ulong();
long long __VERIFIER_nondet_longlong();
unsigned long long __VERIFIER_nondet_ulonglong();
short __VERIFIER_nondet_short();
unsigned short __VERIFIER_nondet_ushort();
char __VERIFIER_nondet_char();
unsigned char __VERIFIER_nondet_uchar();
signed char __VERIFIER_nondet_schar();
_Bool __VERIFIER_nondet_bool();
float __VERIFIER_nondet_float();
double __VERIFIER_nondet_double();

void __VERIFIER_nondet_memory(void *, __SIZE_TYPE__);

void __VERIFIER_error();
void __VERIFIER_assume(int);
void __VERIFIER_atomic_begin();
void __VERIFIER_atomic_end();

/* Support for CPROVER R_OK: This should return True if reading length bytes 
 * of addr will not extrapolate the object that addr is pointing to.
 */
_Bool __ESBMC_r_ok(void *, unsigned long);

/* Causes a verification error when its call is reachable; internal use in math
 * models */
_Noreturn void __ESBMC_unreachable();
/* Quantifiers
 * Right now we only support one element and they transform the symbol into a nondet one (for the closure)
 * For example:
 *
 * int i = 0;
 * __ESBMC_forall(&i, i < 0);
 *
 * This will return false, because 'i' became a local variable i.e, it means "forall i \in [min(int), (max(int))] . i < 0"
 *
 * The body may call functions built from local declarations, straight-line
 * assignments, if/else, and loops with a statically constant trip count: such a
 * callee is summarized (loops unrolled, branches muxed) into a single pure
 * expression (GitHub #6154).  Functions with a data-dependent trip count,
 * pointer/array writes, recursion, or other non-summarizable shapes are still
 * rejected inside a quantifier. */

_Bool __ESBMC_forall(void*, _Bool);
_Bool __ESBMC_exists(void*, _Bool);

/* This function is used to check loop invariants
 * It should be run with multi-property:
 * 1. Check if it is preserved in the loop
 * 2. Use the invariants to help the following of the loop continue with a simple assumption
 */
void __ESBMC_loop_invariant(_Bool);

/* __ESBMC_loop_decreases(e): a variant of the loop that follows. Under
 * --loop-invariant-check every iteration must start with e >= 0 (for a
 * signed e) and end with e smaller.
 */
void __ESBMC_loop_decreases(long long);

// Violation-witness: seg_idx identifies the segment; constraint is the assumption.
void __ESBMC_witness_assume(int, _Bool);

/* __ESBMC_loop_assigns: specifies memory locations a loop may modify.
 * Used with --loop-frame-rule for frame condition enforcement.
 * Variables NOT in this set are assumed unchanged across loop iterations.
 *
 * Usage (place before loop, after __ESBMC_loop_invariant):
 *   __ESBMC_loop_invariant(i >= 0 && i < n);
 *   __ESBMC_loop_assigns(i);
 *   for (i = 0; ...) { ... }
 */
void __ESBMC_loop_assigns_impl(const void *, ...);
#define __ESBMC_loop_assigns_1(a) __ESBMC_loop_assigns_impl(&(a))
#define __ESBMC_loop_assigns_2(a,b) __ESBMC_loop_assigns_impl(&(a),&(b))
#define __ESBMC_loop_assigns_3(a,b,c) __ESBMC_loop_assigns_impl(&(a),&(b),&(c))
#define __ESBMC_loop_assigns_4(a,b,c,d) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d))
#define __ESBMC_loop_assigns_5(a,b,c,d,e) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e))
#define __ESBMC_loop_assigns_6(a,b,c,d,e,f) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f))
#define __ESBMC_loop_assigns_7(a,b,c,d,e,f,g) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g))
#define __ESBMC_loop_assigns_8(a,b,c,d,e,f,g,h) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h))
#define __ESBMC_loop_assigns_9(a,b,c,d,e,f,g,h,i) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i))
#define __ESBMC_loop_assigns_10(a,b,c,d,e,f,g,h,i,j) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j))
#define __ESBMC_loop_assigns_11(a,b,c,d,e,f,g,h,i,j,k) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k))
#define __ESBMC_loop_assigns_12(a,b,c,d,e,f,g,h,i,j,k,l) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l))
#define __ESBMC_loop_assigns_13(a,b,c,d,e,f,g,h,i,j,k,l,m) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m))
#define __ESBMC_loop_assigns_14(a,b,c,d,e,f,g,h,i,j,k,l,m,n) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n))
#define __ESBMC_loop_assigns_15(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n),&(o))
#define __ESBMC_loop_assigns_16(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) __ESBMC_loop_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n),&(o),&(p))
#define __ESBMC_loop_assigns_TOO_MANY(...) _Static_assert(0, "__ESBMC_loop_assigns takes at most 16 targets")
#define __ESBMC_loop_assigns_N(_0,_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,_17,_18,_19,_20,_21,_22,_23,_24,_25,_26,_27,_28,_29,_30,_31,_32,_33,_34,_35,_36,_37,_38,_39,_40,_41,_42,_43,_44,_45,_46,_47,_48,_49,_50,_51,_52,_53,_54,_55,_56,_57,_58,_59,_60,_61,_62,_63,_64,N,...) __ESBMC_loop_assigns_##N
#define __ESBMC_loop_assigns(...) __ESBMC_loop_assigns_N(~,##__VA_ARGS__,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)(__VA_ARGS__)

#define __builtin_object_size(ptr, type) \
    __ESBMC_builtin_object_size(ptr, type)

// __ESBMC_unroll(N): sets the number of iterations for the next loop in the code.
void __ESBMC_unroll(int);

#define __ESBMC_contract __attribute__((annotate("__ESBMC_contract")))

/* Function contract annotations: always available so annotated files compile
 * with any ESBMC mode (direct BMC, --enforce-contract, --replace-call-with-contract).
 * In direct BMC: requires/ensures/assigns are dropped (no-ops) by goto_sideeffects.cpp.
 * Active contract enforcement only kicks in with --enforce-contract etc. */
void __ESBMC_requires(_Bool);
void __ESBMC_ensures(_Bool);
/* C++ declares it on lookup with the enclosing function's return type
 * (build_ast.cpp). */
#ifndef __cplusplus
int __ESBMC_return_value;
#endif
/* Cumulative stack bits charged to contract-replaced (summarised) callees.
 * When a contract clause constrains it, each --replace-call-with-contract site
 * adds the callee's real frame size, the same per-local bit count ESBMC charges
 * natively at DECL (framet::grow_stack_frame). Usable in __ESBMC_requires /
 * __ESBMC_ensures like any ghost; __ESBMC_old() over it works unchanged.
 * Zero-initialised. */
__UINT64_TYPE__ __ESBMC_stack_used;
/* The current contract function's frame size in bits, substituted by the
 * contract engine with the exact amount charged to __ESBMC_stack_used on entry.
 * Lets a contract scale a depth bound by the real per-frame size with no
 * hand-written byte literal. Only meaningful inside __ESBMC_requires /
 * __ESBMC_ensures of an enforced or replaced function. */
__UINT64_TYPE__ __ESBMC_frame_size;
void* __ESBMC_old_raw(void*);
#define __ESBMC_old(x) (*(__typeof__(x)*)__ESBMC_old_raw((void*)(&(x))))
#define __ESBMC_and(a, b) ((a) & (b))
#define __ESBMC_or(a, b) ((a) | (b))
#define __ESBMC_implies(a, b) ((!(a)) | (b))
void __ESBMC_assigns_impl(const void *, ...);
#define __ESBMC_assigns_0() __ESBMC_assigns_impl((void*)0)
#define __ESBMC_assigns_1(a) __ESBMC_assigns_impl(&(a))
#define __ESBMC_assigns_2(a,b) __ESBMC_assigns_impl(&(a),&(b))
#define __ESBMC_assigns_3(a,b,c) __ESBMC_assigns_impl(&(a),&(b),&(c))
#define __ESBMC_assigns_4(a,b,c,d) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d))
#define __ESBMC_assigns_5(a,b,c,d,e) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e))
#define __ESBMC_assigns_6(a,b,c,d,e,f) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f))
#define __ESBMC_assigns_7(a,b,c,d,e,f,g) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g))
#define __ESBMC_assigns_8(a,b,c,d,e,f,g,h) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h))
#define __ESBMC_assigns_9(a,b,c,d,e,f,g,h,i) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i))
#define __ESBMC_assigns_10(a,b,c,d,e,f,g,h,i,j) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j))
#define __ESBMC_assigns_11(a,b,c,d,e,f,g,h,i,j,k) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k))
#define __ESBMC_assigns_12(a,b,c,d,e,f,g,h,i,j,k,l) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l))
#define __ESBMC_assigns_13(a,b,c,d,e,f,g,h,i,j,k,l,m) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m))
#define __ESBMC_assigns_14(a,b,c,d,e,f,g,h,i,j,k,l,m,n) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n))
#define __ESBMC_assigns_15(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n),&(o))
#define __ESBMC_assigns_16(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) __ESBMC_assigns_impl(&(a),&(b),&(c),&(d),&(e),&(f),&(g),&(h),&(i),&(j),&(k),&(l),&(m),&(n),&(o),&(p))
#define __ESBMC_assigns_TOO_MANY(...) _Static_assert(0, "__ESBMC_assigns takes at most 16 targets")
#define __ESBMC_assigns_N(_0,_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,_17,_18,_19,_20,_21,_22,_23,_24,_25,_26,_27,_28,_29,_30,_31,_32,_33,_34,_35,_36,_37,_38,_39,_40,_41,_42,_43,_44,_45,_46,_47,_48,_49,_50,_51,_52,_53,_54,_55,_56,_57,_58,_59,_60,_61,_62,_63,_64,N,...) __ESBMC_assigns_##N
#define __ESBMC_assigns(...) __ESBMC_assigns_N(~,##__VA_ARGS__,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,TOO_MANY,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)(__VA_ARGS__)
    )";

  if (config.ansi_c.cheri)
  {
    intrinsics += R"(
__SIZE_TYPE__ __esbmc_cheri_length_get(void *__capability);
void *__capability __esbmc_cheri_bounds_set(void *__capability, __SIZE_TYPE__);
__SIZE_TYPE__ __esbmc_cheri_base_get(void *__capability);
#if __ESBMC_CHERI__ == 128
__UINT64_TYPE__ __esbmc_cheri_top_get(void *__capability);
__SIZE_TYPE__ __esbmc_cheri_perms_get(void *__capability);
__UINT16_TYPE__ __esbmc_cheri_flags_get(void *__capability);
__UINT32_TYPE__ __esbmc_cheri_type_get(void *__capability);
_Bool __esbmc_cheri_sealed_get(void *__capability);
#endif
__UINT64_TYPE__ __esbmc_clzll(__UINT64_TYPE__);

struct cap_info {__SIZE_TYPE__ base; __SIZE_TYPE__ top;};

__attribute__((annotate("__ESBMC_inf_size")))
struct cap_info __ESBMC_cheri_info[1];
    )";
  }

  return intrinsics;
}
