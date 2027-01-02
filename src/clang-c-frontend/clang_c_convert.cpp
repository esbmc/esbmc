#include <util/base/compiler_defs.h>
#include <cctype>
// Remove warnings from Clang headers
CC_DIAGNOSTIC_PUSH()
CC_DIAGNOSTIC_IGNORE_LLVM_CHECKS()
#include <clang/AST/Attr.h>
#include <clang/AST/Mangle.h>
#include <clang/AST/Expr.h>
#include <clang/AST/ExprCXX.h> /* clang::TypeTraitExpr */
#include <clang/AST/ParentMapContext.h>
#include <clang/AST/RecordLayout.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/QualTypeNames.h>
#include <clang/AST/Type.h>
#include <clang/Basic/Version.inc>
#include <clang/Basic/Builtins.h>
#include <clang/Index/USRGeneration.h>
#include <clang/Frontend/ASTUnit.h>
#include <llvm/Support/Regex.h>
#include <llvm/Support/SaveAndRestore.h>
#include <llvm/Support/raw_os_ostream.h>
#include <clang-c-frontend/clang_ast_dump.h>
CC_DIAGNOSTIC_POP()

#include <ac_config.h>
#include <clang-c-frontend/clang_c_convert.h>
#include <clang-c-frontend/builtin_names.h>
#include <clang-c-frontend/typecast.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/message/message.h>
#include <util/arith/mp_arith.h>
#include <util/irep/pad_names.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/expr/symbolic_types.h>
#include <clang-c-frontend/clang_c_base_layout.h>
#include <util/symtab/base_subobject.h>

#include <boost/algorithm/string/replace.hpp>

clang_c_convertert::clang_c_convertert(
  contextt &_context,
  std::unique_ptr<clang::ASTUnit> &_AST,
  irep_idt _mode)
  : ASTContext(nullptr),
    context(_context),
    ns(context),
    AST(_AST),
    mode(_mode),
    anon_symbol("clang_c_convertert::"),
    current_scope_var_num(1),
    current_block(nullptr),
    sm(nullptr),
    current_functionDecl(nullptr)
{
}

bool clang_c_convertert::convert()
{
  if (convert_top_level_decl())
    return true;

  return false;
}

bool clang_c_convertert::convert_top_level_decl()
{
  if (AST)
  {
    ASTContext = &AST->getASTContext();

    std::unordered_set<std::string> seen;
    if (!ASTContext->getLangOpts().CPlusPlus)
      collect_later_tags(*ASTContext->getTranslationUnitDecl(), seen);

    // This is the whole translation unit. We don't represent it internally
    exprt dummy_decl;
    if (get_decl(*ASTContext->getTranslationUnitDecl(), dummy_decl))
      return true;
  }

  assert(current_functionDecl == nullptr);

  return false;
}

void clang_c_convertert::collect_later_tags(
  const clang::DeclContext &context,
  std::unordered_set<std::string> &seen)
{
  for (const clang::Decl *decl : context.decls())
  {
    const auto *record = llvm::dyn_cast<clang::RecordDecl>(decl);
    if (!record || !record->isCompleteDefinition())
      continue;
    if (
      !record->getName().empty() &&
      !seen.insert(record->getName().str()).second)
      later_tags.insert(record);
    // C declares the tags inside a struct at the scope around it.
    collect_later_tags(*record, seen);
  }
}

// This method convert declarations. They are called when those declarations
// are to be added to the context. If a variable or function is being called
// but then get_decl_ref is called instead
bool clang_c_convertert::get_decl(const clang::Decl &decl, exprt &new_expr)
{
  new_expr = code_skipt();

  switch (decl.getKind())
  {
  // GNU local label: `__label__ l;` only scopes the name, and the label
  // itself is placed by the LabelStmt, so the declaration emits nothing. It
  // reaches here inside a DeclStmt, whose operands must be statements --
  // yielding an expression made goto-convert abort on "label" (issue #4076).
  case clang::Decl::Label:
    new_expr = code_skipt();
    break;

  // Declaration of variables
  case clang::Decl::Var:
  case clang::Decl::VarTemplateSpecialization:
  // C++17 structured binding: `auto [a, b] = expr;`. The DecompositionDecl
  // holds the source object as an unnamed VarDecl; references to each
  // BindingDecl expand to its getBinding() expression in get_decl_ref.
  case clang::Decl::Decomposition:
  {
    const clang::VarDecl &vd = static_cast<const clang::VarDecl &>(decl);
    return get_var(vd, new_expr);
  }

  // BindingDecls have no standalone storage; their references resolve to
  // the holder's binding sub-expression in get_decl_ref. Skip here.
  case clang::Decl::Binding:
    break;

  // Declaration of function's parameter
  case clang::Decl::ParmVar:
  {
    const clang::ParmVarDecl &param =
      static_cast<const clang::ParmVarDecl &>(decl);
    return get_function_param(param, new_expr);
  }

  // Declaration of functions
  case clang::Decl::Function:
  {
    const clang::FunctionDecl &fd =
      static_cast<const clang::FunctionDecl &>(decl);

    // We can safely ignore any expr generated when parsing C code
    // In C++ mode, methods are initially parsed as function and
    // need to be added to the class scope
    exprt dummy;
    return get_function(fd, dummy);
  }

  // Field inside a struct/union
  case clang::Decl::Field:
  {
    const clang::FieldDecl &fd = static_cast<const clang::FieldDecl &>(decl);

    typet t;
    if (get_type(fd.getType(), t))
      return true;
    size_flexible_array_member(fd, t);

    std::string id;
    std::string name;
    get_decl_name(fd, name, id);

    struct_union_typet::componentt comp(id, name, t);
    if (fd.isBitField())
    {
      if (wrap_bitfield_type_if_needed(fd, comp.type()))
        return true;

#if LLVM_VERSION_MAJOR > 18
      comp.set_is_unnamed_bitfield(fd.isUnnamedBitField());
#else
      comp.set_is_unnamed_bitfield(fd.isUnnamedBitfield());
#endif
    }

    // set location
    locationt location_begin;
    get_location_from_decl(fd, location_begin);
    comp.location() = std::move(location_begin);

    new_expr.swap(comp);
    break;
  }

  case clang::Decl::IndirectField:
  {
    const clang::IndirectFieldDecl &fd =
      static_cast<const clang::IndirectFieldDecl &>(decl);

    typet t;
    if (get_type(fd.getType(), t))
      return true;

    std::string id;
    std::string name;
    get_decl_name(*fd.getAnonField(), name, id);

    struct_union_typet::componentt comp(id, name, t);
    if (fd.getAnonField()->isBitField())
    {
      exprt width;
      if (get_expr(*fd.getAnonField()->getBitWidth(), width))
        return true;

      comp.type().width(width.cformat());
      comp.type().set("#bitfield", true);
      comp.type().subtype() = std::move(t);
#if LLVM_VERSION_MAJOR > 18
      comp.set_is_unnamed_bitfield(fd.getAnonField()->isUnnamedBitField());
#else
      comp.set_is_unnamed_bitfield(fd.getAnonField()->isUnnamedBitfield());
#endif
    }

    new_expr.swap(comp);
    break;
  }

  // A record is a struct/union/class/enum
  case clang::Decl::Record:
  {
    const clang::RecordDecl &record =
      static_cast<const clang::RecordDecl &>(decl);

    if (get_struct_union_class(record))
      return true;

    break;
  }

  case clang::Decl::TranslationUnit:
  {
    const clang::TranslationUnitDecl &tu =
      static_cast<const clang::TranslationUnitDecl &>(decl);

    for (auto const &decl : tu.decls())
    {
      // This is a global declaration (variable, function, struct, etc)
      // We don't need the exprt, it will be automatically added to the
      // context
      exprt dummy_decl;
      if (get_decl(*decl, dummy_decl))
        return true;
    }

    break;
  }

  // This is an empty declaration. An lost semicolon on the
  // code is an empty declaration
  case clang::Decl::Empty:

  // If this fails, clang will not generate the ASTs, we can
  // safely skip it
  case clang::Decl::StaticAssert:

  // Enum declaration and values, we can safely skip them as
  // any occurrence of those will be converted to int type (enum)
  // or integer value (enum constant)
  case clang::Decl::Enum:
  case clang::Decl::EnumConstant:

  // Typedef declaration, we can ignore this; clang will give us
  // the underlying type defined by the typedef, so we don't need
  // to add them to the context
  case clang::Decl::Typedef:

  // CTAD deduction guides (C++17): clang materialises specialisations
  // through the guide, so the guide itself has no runtime form.
  case clang::Decl::CXXDeductionGuide:

  // C++20 concept definitions: clang evaluates the constraint at template
  // instantiation time, so the ConceptDecl itself has no runtime form.
  case clang::Decl::Concept:

  // #pragma comment only passes directives to the linker (#2320).
  case clang::Decl::PragmaComment:
    break;

  // We pretty much ignore this information, clang does the expansion for us.
  // Will keep the warning just in case we eventually make a nondet use.
  case clang::Decl::BuiltinTemplate:
  {
    // expanded by clang itself (e.g. make_seq<int,5> ==> [0,1,2,3,4])
    const clang::BuiltinTemplateDecl &btd =
      static_cast<const clang::BuiltinTemplateDecl &>(decl);
    log_debug(
      "[CPP]",
      "Unsupported builtin template kind id: {}",
      (int)btd.getBuiltinTemplateKind());
    break;
  }
  default:
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);

    ross << "unrecognized / unimplemented clang declaration "
         << decl.getDeclKindName() << "\n";
    decl.dump(ross);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }

  return false;
}

/* The decl a RecordType carries need not be the defining one; resolve to the
 * definition so a caller does not register a record that stays incomplete
 * (#7643). Hand-rolled: getDefinitionOrSelf() is LLVM >= 21. */
static const clang::RecordDecl &defining_decl(const clang::RecordDecl &rd)
{
  if (!rd.isCompleteDefinition())
    if (const clang::RecordDecl *def = rd.getDefinition())
      return *def;
  return rd;
}

/* A record symbol carrying the placeholder put in the context before its
 * fields are converted, under either spelling. */
static bool holds_incomplete_record(const typet &t)
{
  return t.incomplete() || t.id() == "incomplete_struct";
}

bool clang_c_convertert::get_struct_union_class(const clang::RecordDecl &rd)
{
  if (rd.isInterface())
  {
    log_error("Interface is not supported");
    return true;
  }

  std::string id;
  std::string name;
  get_decl_name(rd, name, id);

  locationt location_begin;
  get_location_from_decl(rd, location_begin);

  irep_idt c_tag = rd.isUnion() ? typet::t_union : typet::t_struct;

  // Check if the symbol is already added to the context, do nothing if it is
  // already in the context.
  symbolt *sym = context.find_symbol(id);
  if (!sym)
  {
    /* First put a symbol with a incomplete type into the context, then resolve
     * all subtypes and finally set this symbol's correctly resolved type. */
    struct_union_typet t("incomplete_" + c_tag.as_string());
    t.location() = location_begin;
    t.incomplete(true); /* for now just a declaration */
    t.tag(name);

    symbolt symbol;
    get_default_symbol(
      symbol,
      get_modulename_from_path(location_begin.file().as_string()),
      t,
      name,
      id,
      location_begin);

    symbol.is_type = true;

    // We have to add the struct/union/class to the context before converting
    // its fields because there might be recursive struct/union/class (pointers)
    // and the code at get_type, case clang::Type::Record, needs to find the
    // correct type (itself). Note that the type is incomplete at this stage, it
    // doesn't contain the fields, which are added to the symbol later on this
    // method.

    sym = context.move_symbol_to_context(symbol);
  }

  assert(sym->is_type);

  // TODO: Fix me when we have a test case using C++ union.
  //       A C++ union can have member functions but not virtual functions.
  //       Just use struct_typet for C++?

  /* Don't continue to parse if it doesn't have a complete definition, yet.
   * This can happen in two cases:
   * a) there is no complete type definition in the translation unit, or
   * b) the type is being referred to under a pointer inside another type
   *    definition and up to this definition has not been defined, yet.
   */
  if (!rd.isCompleteDefinition())
    return false;

  /* Convert only while the symbol still holds the incomplete type put there
   * above. A record whose conversion is in progress can be re-entered -- a
   * field of X reaches Y and Y's base is X (#2323,
   * regression/esbmc-cpp/bug_fixes/github_2323_2) -- because get_base_map
   * (clang_cpp_convert.cpp:3390) is not gated on find_symbol the way
   * get_type's Record arm is. That arrival must fall through rather than bail,
   * which is why the id is tested as well as the flag (de9158daeb); it
   * terminates because every non-re-entrant arrival inserts its symbol
   * first. */
  if (!holds_incomplete_record(sym->get_type()))
    return false;

  clang::RecordDecl *rd_def = rd.getDefinition();
  assert(rd_def);

  /* it has a definition, now build the complete type */
  struct_union_typet t(c_tag);
  t.tag(name);

  /* Struct not complete yet. Still need methods. */
  t.incomplete(true);

  /* update location with that of the type's definition */
  get_location_from_decl(*rd_def, t.location());

  // We have to add fields before methods as the fields are likely to be used
  // in the methods
  if (get_struct_union_class_fields(*rd_def, t))
    return true;

  if (process_record_layout_attributes(*rd_def, t))
    return true;

  /* We successfully constructed the type of this symbol; complete the
   * incomplete-type symbol with the now-complete type definition, in place.
   * The order of definitions in the context matters — this type must be
   * defined after any of the types it is composed of — so move it to the
   * back of the insertion order afterwards. Since #7643 a record reached
   * through a pointer field is converted eagerly, so a record composed of it
   * can precede it; goto2c re-sorts compound types (goto2c_preprocess.cpp).
   *
   * Refresh `sym` by id: get_struct_union_class_fields() above can recurse
   * through field types into other records, and any of those recursions may
   * reorder/complete the same record, leaving the outer `sym` stale. A fresh
   * find_symbol() avoids using a stale pointer. (The symbol table is
   * node-based, so updating in place and relocating no longer dangles or
   * copies the symbol.) */
  sym = context.find_symbol(id);
  assert(sym && "symbol disappeared from context during field conversion");

  /* Recursive field conversion can re-enter this record and complete it.
   * The incomplete flag is removed only after all fields and methods have
   * been processed, so a complete type here means another invocation has
   * already completed this type. */
  if (!holds_incomplete_record(sym->get_type()))
    return false;

  sym->set_type(t);
  sym = context.reorder_symbol_to_back(id);

  {
    typet t = sym->get_type();
    if (get_struct_union_class_methods_decls(*rd_def, t))
    {
      sym->set_type(std::move(t));
      return true;
    }
    /* Converting the methods can complete this record too, by way of a class
     * derived from it. */
    if (!holds_incomplete_record(sym->get_type()))
      return false;
    // Struct is complete
    t.remove(irept::a_incomplete);
    sym->set_type(std::move(t));
  }

  return false;
}

bool clang_c_convertert::get_struct_union_class_fields(
  const clang::RecordDecl &recordd,
  struct_union_typet &type)
{
  // First, parse the fields
  for (auto const *field : recordd.fields())
  {
    struct_typet::componentt comp;
    if (get_decl(*field, comp))
      return true;

    // Check for alignment attributes
    if (check_alignment_attributes(field, comp))
      return true;

    // Don't add fields that have global storage (e.g., static)
    if (is_field_global_storage(field))
      continue;

    type.components().push_back(comp);
  }

  return false;
}

bool clang_c_convertert::get_struct_union_class_methods_decls(
  const clang::RecordDecl &,
  typet &)
{
  // We don't add methods or static members to the struct in C
  return false;
}

/// A C++ function-local static whose initializer is not a constant runs it
/// on the first pass through the declaration ([stmt.dcl]/3), so it must not be
/// hoisted into static_lifetime_init.
bool clang_c_convertert::has_dynamic_local_init(const clang::VarDecl &vd) const
{
  return ASTContext->getLangOpts().CPlusPlus && vd.isStaticLocal() &&
         vd.hasInit() && !vd.hasConstantInitialization();
}

/// Whether the definition @p vd takes its symbol's place in the order, and its
/// contents, from an earlier declaration.
static bool defines_init_order(const clang::VarDecl &vd)
{
  // A C initializer is constant, so it depends only on the compound literals it
  // has, whose symbols are added with it (#13806).
  if (!vd.getASTContext().getLangOpts().CPlusPlus)
    return true;

  // C++ class static members are inserted when the class body is processed
  // (in declaration order), but their out-of-class definitions appear later
  // in textual order, and the later definition supplies the complete type
  // (e.g. an array's real size). In AST, nodes are also generated for the
  // template instantiation, already initialized — skip those.
  return vd.isStaticDataMember() && vd.isOutOfLine() &&
         vd.getTemplateSpecializationKind() != clang::TSK_ImplicitInstantiation;
}

/// The static-storage arm of get_var: converts @p vd's initializer and adds
/// @p symbol to the context.
bool clang_c_convertert::get_static_var_init(
  const clang::VarDecl &vd,
  symbolt &symbol,
  const typet &t,
  const locationt &location_begin,
  exprt &new_expr)
{
  const bool dynamic_local_init = has_dynamic_local_init(vd);
  symbolt *added_symbol = nullptr;
  /* Static symbols can't refer to themselves in the initializer (which the
   * 'else' case handles) as it would not be constant then.
   *
   * We need to get the initializer first, since it can contain compound
   * literals (with their own initialization) that this variable here is
   * initialized to:
   *
   * int x = (int){5};
   *
   * This creates a new symbol for the compound literal, and x's initializer
   * should point to that (already initialized) symbol. As
   * static_lifetime_init() expects the symbols to be initialized in the order
   * they are put into the context, by getting the RHS first, we avoid first
   * initializing 'x' and then the compound literal symbol, which would be
   * wrong.
   */

  /* Since this is in static storage context, pretend that any surrounding
   * block does not exist in order to force declarations by the RHS to appear
   * in file scope as well. Technically, this is not fully correct, as the
   * initialization of x in
   *
   * void f() {
   *   static int x = 42;
   * }
   *
   * should only occur the first time f() is run, but for C this makes no
   * difference as x cannot be accessed outside of f() anyway and the
   * initializer can't have side-effects (it's a constant expression). */
  /* C++ lets that initializer have side effects and runs it on the first
   * pass through the declaration, so a dynamic one is lowered there by
   * goto_convert (see has_dynamic_local_init) and converted in the
   * function's scope. */
  const clang::Stmt *stmt = &elided_copy_source(*vd.getInit());
  code_blockt *orig = current_block;
  llvm::SaveAndRestore<bool> static_init(in_ctor_initializer, false);
  if (!dynamic_local_init)
    current_block = nullptr;

  exprt val;
  bool r = get_expr(*stmt, val);
  current_block = orig;
  if (r)
    return true;

  bool aggregate_without_init =
    is_aggregate_type(vd.getType()) &&
    stmt->getStmtClass() == clang::Stmt::CXXConstructExprClass;

  // An array of a class type with a non-trivial constructor is an aggregate,
  // but its CXXConstructExpr is not a no-op: every element must be
  // constructed.  Keep the constructor call so static_lifetime_init (via
  // clang_cpp_maint::adjust_init) can expand it into per-element calls;
  // otherwise the element constructors are silently dropped and any side
  // effect (e.g. a global counter bumped by the ctor) never happens.  See
  // regression esbmc-cpp/gcc-template-tests/ctor2.
  if (aggregate_without_init)
  {
    const auto &construct_expr =
      static_cast<const clang::CXXConstructExpr &>(*stmt);
    const clang::CXXConstructorDecl *ctor = construct_expr.getConstructor();
    if (ctor && !ctor->isTrivial())
      aggregate_without_init = false;
  }

  // Erased, the symbol is added again at the end, where static_lifetime_init()
  // initializes it after what its initializer reads.
  if (defines_init_order(vd) && context.find_symbol(symbol.id))
    context.erase_symbol(symbol.id);

  aggregate_without_init &= !dynamic_local_init;
  if (convert_initializer_type(vd, t, symbol, val))
    return true;
  added_symbol = context.move_symbol_to_context(symbol);
  if (!aggregate_without_init && !dynamic_local_init)
    added_symbol->set_value(val);

  code_declt decl(symbol_expr(*added_symbol));
  decl.location() = location_begin;
  if (!aggregate_without_init)
    decl.operands().push_back(val);
  if (dynamic_local_init)
    add_init_guard(*added_symbol);

  new_expr = std::move(decl);
  return false;
}

/// The flag goto_convert tests to run @p var's initializer only once; its
/// presence in the symbol table is what marks the initializer as dynamic, so
/// it survives the declaration's round trip through IREP2.
void clang_c_convertert::add_init_guard(const symbolt &var)
{
  symbolt guard;
  guard.id = var.id.as_string() + "$init_guard";
  guard.name = var.name.as_string() + "$init_guard";
  guard.set_type(get_bool_type());
  guard.mode = var.mode;
  guard.module = var.module;
  guard.location = var.location;
  guard.lvalue = true;
  guard.static_lifetime = true;
  guard.file_local = true;
  guard.is_thread_local = var.is_thread_local;
  guard.set_value(gen_false_expr());
  context.move_symbol_to_context(guard);
}

bool clang_c_convertert::snapshot_vla_sizes(
  const clang::Decl &decl,
  codet &dest)
{
  clang::QualType type;
  if (const auto *vd = llvm::dyn_cast<clang::VarDecl>(&decl))
    type = vd->getType();
  else if (const auto *td = llvm::dyn_cast<clang::TypedefNameDecl>(&decl))
    type = td->getUnderlyingType();
  if (!current_block || type.isNull())
    return false;

  locationt loc;
  get_location_from_decl(decl, loc);
  const clang::Type *t = type.getTypePtr();
  while (t)
  {
    t = t->getUnqualifiedDesugaredType();
    if (const auto *ptr = llvm::dyn_cast<clang::PointerType>(t))
    {
      t = ptr->getPointeeType().getTypePtr();
      continue;
    }
    const auto *arr = llvm::dyn_cast<clang::ArrayType>(t);
    if (!arr)
      break;
    t = arr->getElementType().getTypePtr();

    const auto *vla = llvm::dyn_cast<clang::VariableArrayType>(arr);
    const clang::Expr *size = vla ? vla->getSizeExpr() : nullptr;
    if (!size || vla_size_snapshots.contains(size))
      continue;

    exprt value;
    if (get_expr(*size, value))
      return true;

    const std::string path = loc.file().as_string();
    symbolt &sym = anon_symbol.new_symbol(
      context,
      value.type(),
      path + ":" + loc.get_line().as_string() + "$vla-size$");
    get_default_symbol(
      sym, get_modulename_from_path(path), value.type(), sym.name, sym.id, loc);
    sym.file_local = true;
    sym.lvalue = true;

    code_declt decl(symbol_expr(sym));
    decl.copy_to_operands(value);
    decl.location() = loc;
    dest.move_to_operands(decl);
    vla_size_snapshots.emplace(size, symbol_expr(sym));
  }
  return false;
}

bool clang_c_convertert::get_vla_size(const clang::Expr &size, exprt &new_expr)
{
  auto snap = vla_size_snapshots.find(&size);
  if (snap == vla_size_snapshots.end())
    return get_expr(size, new_expr);
  new_expr = snap->second;
  return false;
}

const clang::Expr &
clang_c_convertert::elided_copy_source(const clang::Expr &init)
{
  return init;
}

bool clang_c_convertert::get_var(const clang::VarDecl &vd, exprt &new_expr)
{
  // Get type. An array declared without a size takes it from a later
  // declaration (C17 6.2.7p4), which the last one's type includes.
  typet t;
  const clang::VarDecl &sized =
    vd.getType()->isIncompleteArrayType() ? *vd.getMostRecentDecl() : vd;
  if (get_type(sized.getType(), t))
    return true;

  // Check if we annotated it to have an infinity size
  bool no_slice = false;
  if (vd.hasAttrs())
  {
    for (auto const &attr : vd.getAttrs())
    {
      if (const auto *a = llvm::dyn_cast<clang::AnnotateAttr>(attr))
      {
        const std::string &name = a->getAnnotation().str();
        if (name == "__ESBMC_inf_size")
        {
          assert(t.is_array());
          t.size(exprt("infinity", size_type()));
        }
        else if (name == "__ESBMC_no_slice")
          no_slice = true;
      }
      else if (attr->getKind() == clang::attr::Aligned)
      {
        const clang::AlignedAttr &aattr =
          static_cast<const clang::AlignedAttr &>(*attr);

        if (process_aligned_attribute(aattr, t))
          return true;
      }
      else
        continue;
    }
  }

  // Get id and name
  std::string id;
  std::string name;
  get_decl_name(vd, name, id);

  if (no_slice)
    config.no_slice_names.emplace(id);

  locationt location_begin;
  get_location_from_decl(vd, location_begin);

  symbolt symbol;
  get_default_symbol(
    symbol,
    get_modulename_from_path(location_begin.file().as_string()),
    t,
    name,
    id,
    location_begin);

  symbol.lvalue = true;
  symbol.static_lifetime = vd.hasGlobalStorage();
  // extern variables with initializers are no longer considered extern
  // in the resulting object file by at least gcc.
  // See TC linking-8 or try readelf -s on main_init_extern.o
  symbol.is_extern = vd.hasExternalStorage() && !vd.hasInit();
  symbol.file_local = (vd.getStorageClass() == clang::SC_Static) ||
                      (!vd.isExternallyVisible() && !vd.hasGlobalStorage());
  symbol.is_thread_local = vd.getTLSKind() != clang::VarDecl::TLS_None;

  if (
    symbol.static_lifetime && !symbol.is_extern &&
    (!vd.hasInit() || is_aggregate_type(vd.getType()) ||
     has_dynamic_local_init(vd)))
  {
    // the type might contains symbolic types,
    // replace them with complete types before generating zero initialization

    // Initialize with zero value, if the symbol has initial value,
    // it will be added later on in this method
    {
      exprt v = gen_zero(get_complete_type(t, ns), true);
      v.zero_initializer(true);
      symbol.set_value(std::move(v));
    }
  }

  if (symbol.static_lifetime && vd.hasInit())
    return get_static_var_init(vd, symbol, t, location_begin, new_expr);

  // We have to add the symbol before converting the initial assignment
  // because we might have something like 'int x = x + 1;' which is
  // completely wrong but allowed by the language
  symbolt *added_symbol = context.move_symbol_to_context(symbol);

  code_declt decl(symbol_expr(*added_symbol));
  decl.location() = std::move(location_begin);

  if (vd.hasInit())
  {
    exprt self;
    if (vd.isExceptionVariable())
    {
      self = symbol_expr(*added_symbol);
      catch_parameter = &self;
    }
    exprt val;
    const bool failed = get_expr(elided_copy_source(*vd.getInit()), val);
    catch_parameter = nullptr;
    if (failed)
      return true;

    gen_typecast(ns, val, t);

    added_symbol->set_value(val);
    decl.operands().push_back(val);
  }

  new_expr = std::move(decl);
  return add_cleanup(vd, *added_symbol);
}

/// GCC's cleanup attribute: the call of the cleanup function with @p var's
/// address, which goto_convert runs wherever @p var's scope ends. Like the
/// init guard, it is kept in the symbol table so it survives the
/// declaration's round trip through IREP2.
bool clang_c_convertert::add_cleanup(
  const clang::VarDecl &vd,
  const symbolt &var)
{
  const auto *attr = vd.getAttr<clang::CleanupAttr>();
  if (attr == nullptr)
    return false;

  const clang::FunctionDecl &fd = *attr->getFunctionDecl();
  code_function_callt call;
  typet parameter;
  if (
    get_decl_ref(fd, call.function()) ||
    get_type(fd.getParamDecl(0)->getType(), parameter))
    return true;

  exprt argument = address_of_exprt(symbol_expr(var));
  gen_typecast(ns, argument, parameter);
  call.arguments().push_back(argument);
  call.location() = var.location;

  symbolt cleanup;
  cleanup.id = var.id.as_string() + "$cleanup";
  cleanup.name = var.name.as_string() + "$cleanup";
  cleanup.set_type(empty_typet());
  cleanup.mode = var.mode;
  cleanup.module = var.module;
  cleanup.location = var.location;
  cleanup.file_local = true;
  cleanup.set_value(call);
  context.move_symbol_to_context(cleanup);
  return false;
}

// Clang 22 keeps a constructor/destructor priority as an expression, older
// releases as an int.
[[maybe_unused]] static long
attribute_priority(int priority, const clang::ASTContext &)
{
  return priority;
}

[[maybe_unused]] static long
attribute_priority(const clang::Expr *priority, const clang::ASTContext &ctx)
{
  if (priority == nullptr)
    return clang::ConstructorAttr::DefaultPriority;
  return priority->EvaluateKnownConstInt(ctx).getExtValue();
}

// GCC calls a constructor function before main and a destructor function
// after main returns or exit() is called, by priority (clang_c_maint).
static void annotate_constructor_destructor(
  const clang::FunctionDecl &fd,
  const clang::ASTContext &ctx,
  code_typet &type)
{
  if (const auto *attr = fd.getAttr<clang::ConstructorAttr>())
    type.set("#constructor", attribute_priority(attr->getPriority(), ctx));
  if (const auto *attr = fd.getAttr<clang::DestructorAttr>())
    type.set("#destructor", attribute_priority(attr->getPriority(), ctx));
}

bool clang_c_convertert::get_function_signature(
  const clang::FunctionDecl &fd,
  code_typet &type)
{
  if (get_type(fd.getReturnType(), type.return_type()))
    return true;

  if (fd.isVariadic())
    type.make_ellipsis();

  if (fd.isInlined())
    type.inlined(true);

  if (get_function_params(fd, type.arguments()))
    return true;

  if (fd.isNoReturn())
    type.set("#noreturn", true);

  // Check for __ESBMC_contract annotation
  if (fd.hasAttrs())
  {
    for (const auto *attr : fd.getAttrs())
    {
      if (
        const auto *annot = llvm::dyn_cast<clang::AnnotateAttr>(attr);
        annot && (annot->getAnnotation().str() == "__ESBMC_contract"))

      {
        type.set("#annotated_contract", true);
        break;
      }
    }
  }

  annotate_constructor_destructor(fd, *ASTContext, type);

  // Record the C++ exception specification (noexcept / dynamic throw(...)) as
  // function-boundary metadata on the type. No-op for C.
  annotate_exception_specification(fd, type);

  return false;
}

bool clang_c_convertert::get_function(
  const clang::FunctionDecl &fd,
  exprt &new_expr)
{
  // If the function is not defined but this is not the definition, skip it
  // Continue for virtual method as we need its type to make virtual function
  // table
  if (
    (fd.isDefined() && !fd.isThisDeclarationADefinition()) &&
    (!is_fd_virtual_or_overriding(fd)))
    return false;

  // per https://eel.is/c++draft/dcl.spec.auto#general-14 return types of
  // template functions are only deduced when they are instantiated (i.e. used).
  // We skip all functions with undeduced return types as they should always be
  // unused anyway and the rest of esbmc can't handle undeduced types.
  if (fd.getReturnType()->isUndeducedType())
    return false;

  // Save old_functionDecl, to be restored at the end of this method
  const clang::FunctionDecl *old_functionDecl = current_functionDecl;
  current_functionDecl = &fd;

  // TODO: use fd.isMain to flag and check the flag on clang_c_adjust_expr
  // to saner way to add argc/argv/envp

  // Set initial variable name, it will be used for variables' name
  // This will be reset every time a function is parsed
  current_scope_var_num = 1;

  code_typet type;
  if (get_function_signature(fd, type))
    return true;
  // The entry point does not call it (#13724), so --static-race-check asks.
  if (fd.hasAttr<clang::ConstructorAttr>())
    type.set("#runs_before_main", true);

  locationt location_begin;
  get_location_from_decl(fd, location_begin);

  std::string id;
  std::string name;
  get_decl_name(fd, name, id);

  symbolt symbol;
  get_default_symbol(
    symbol,
    get_modulename_from_path(location_begin.file().as_string()),
    type,
    name,
    id,
    location_begin);

  symbol.lvalue = true;
  symbol.is_extern = fd.getStorageClass() == clang::SC_Extern ||
                     fd.getStorageClass() == clang::SC_PrivateExtern;
  symbol.file_local = (fd.getStorageClass() == clang::SC_Static);

  // Publish the function only after its parameter types are complete.
  symbolt &added_symbol = *context.move_symbol_to_context(symbol);

  // A bodyless re-declaration must not clobber the type of a function that is
  // already defined. The definition's argument list carries the parameter
  // identifiers symex uses to bind call arguments; replacing it with a
  // prototype's nameless arguments silently breaks parameter passing. This
  // surfaces when several frontends share one context and each prepends the
  // same intrinsic prototypes — e.g. c2goto registers both the C and C++
  // frontends, and clang_cpp re-declares the nameless
  // __VERIFIER_nondet_memory prototype after the C definition with its named
  // parameters was already converted (esbmc/esbmc#5298).
  if (!fd.hasBody() && added_symbol.get_value().is_not_nil())
    new_expr.type() = added_symbol.get_type();
  else
  {
    added_symbol.set_type(type);
    new_expr.type() = type;
  }

  // We need: a type, a name, and an optional body.
  // Always call get_function_body so overrides (e.g. the C++ frontend) can
  // synthesise a body for bodyless declarations such as trivial destructors.
  // The base implementation returns immediately when fd.hasBody() is false.
  {
    exprt v = added_symbol.get_value();
    if (get_function_body(fd, v, type))
    {
      added_symbol.set_value(std::move(v));
      return true;
    }
    added_symbol.set_value(std::move(v));
  }

  // Restore old functionDecl
  current_functionDecl = old_functionDecl;

  return false;
}

namespace
{
class addr_label_collectort
  : public clang::RecursiveASTVisitor<addr_label_collectort>
{
public:
  explicit addr_label_collectort(std::vector<const clang::LabelDecl *> &labels)
    : labels(labels)
  {
  }

  bool VisitAddrLabelExpr(clang::AddrLabelExpr *e)
  {
    if (std::find(labels.begin(), labels.end(), e->getLabel()) == labels.end())
      labels.push_back(e->getLabel());
    return true;
  }

private:
  std::vector<const clang::LabelDecl *> &labels;
};
} // namespace

/// The value standing for the address of the `index`-th address-taken label.
static exprt label_address(std::size_t index)
{
  const BigInt id(index + 1);
  return constant_exprt(
    integer2binary(id, bv_width(size_type())), integer2string(id), size_type());
}

/// Reinterpret \p expr's object representation as \p type, where a typecast
/// would convert its value.
static void make_bitcast(exprt &expr, const typet &type)
{
  if (expr.type() == type)
    return;

  exprt bc("bitcast", type);
  bc.copy_to_operands(expr);
  expr.swap(bc);
}

/// Whether clang's CK_BitCast from \p from to \p to reinterprets the bits of
/// a vector as another vector or scalar of its size (#7905), rather than
/// converting a pointer. An operand ESBMC does not model -- a header's call to
/// a builtin it lacks -- keeps the typecast path.
static bool is_vector_bit_cast(const typet &from, const typet &to)
{
  auto carries_bits = [](const typet &t) {
    return t.is_vector() || t.id() == typet::t_signedbv ||
           t.id() == typet::t_unsignedbv || t.id() == typet::t_floatbv ||
           t.id() == typet::t_fixedbv;
  };
  return (from.is_vector() || to.is_vector()) && carries_bits(from) &&
         carries_bits(to);
}

static void
convert_bit_cast(const namespacet &ns, exprt &expr, const typet &type)
{
  if (is_vector_bit_cast(ns.follow(expr.type()), ns.follow(type)))
    make_bitcast(expr, type);
  else
    gen_typecast(ns, expr, type);
}

void clang_c_convertert::collect_address_taken_labels(const clang::Stmt &body)
{
  address_taken_labels.clear();
  addr_label_collectort(address_taken_labels)
    .TraverseStmt(const_cast<clang::Stmt *>(&body));
}

bool clang_c_convertert::get_function_body(
  const clang::FunctionDecl &fd,
  exprt &new_expr,
  const code_typet &)
{
  if (!fd.hasBody())
    return false;

  // A nested body -- a lambda's call operator, a local class method -- is
  // converted while the enclosing body is still mid-conversion, so the label
  // set has to be stacked rather than merely reset: clearing it would leave
  // the enclosing function's later `&&L` with nothing to resolve against.
  std::vector<const clang::LabelDecl *> outer_labels;
  outer_labels.swap(address_taken_labels);
  collect_address_taken_labels(*fd.getBody());

  exprt body_exprt;
  const bool failed = get_expr(*fd.getBody(), body_exprt);
  address_taken_labels.swap(outer_labels);
  if (failed)
    return true; // return true if failing to parse function body

  new_expr = std::move(body_exprt);
  return false;
}

bool clang_c_convertert::get_function_params(
  const clang::FunctionDecl &fd,
  code_typet::argumentst &params)
{
  if (fd.parameters().empty()) // return if no parameter
    return false;

  for (auto const &pdecl : fd.parameters())
  {
    code_typet::argumentt param;
    if (get_function_param(*pdecl, param))
      return true; // return true if failing to parse a parameter

    params.push_back(param);
  }

  return false;
}

bool clang_c_convertert::get_function_param(
  const clang::ParmVarDecl &pd,
  exprt &param)
{
  typet param_type;
  if (get_type(pd.getOriginalType(), param_type))
    return true;

  if (param_type.is_array())
  {
    param_type.id("pointer");
    param_type.remove("size");
    param_type.remove("#constant");
  }
  else if (param_type.is_code())
  {
    param_type = pointer_typet(param_type);
  }

  std::string id;
  std::string name;
  get_decl_name(pd, name, id);

  param = code_typet::argumentt();
  param.type() = param_type;
  param.cmt_base_name(name);

  if (id.empty() && name.empty())
    name_param_and_continue(pd, id, name, param);

  locationt location_begin;
  get_location_from_decl(pd, location_begin);

  param.cmt_identifier(id);
  param.location() = location_begin;

  // TODO: we can remove the following code once irep1 is dead, there
  // is no need to add the function argument to the symbol table,
  // as nothing relies on it. However, if we remove this now, the migrate
  // code will wrongly assume the symbol to be level1, as it generates
  // level0 symbol only if they are already on the context
  symbolt param_symbol;
  get_default_symbol(
    param_symbol,
    get_modulename_from_path(location_begin.file().as_string()),
    param_type,
    name,
    id,
    location_begin);

  param_symbol.lvalue = true;
  param_symbol.is_parameter = true;
  param_symbol.file_local = true;

  const clang::FunctionDecl &fd =
    static_cast<const clang::FunctionDecl &>(*pd.getParentFunctionOrMethod());

  // If the function is not defined, we don't need to add its parameter
  // to the context, they will never be used
  if (!fd.isDefined())
    return false;

  context.move_symbol_to_context(param_symbol);
  return false;
}

void clang_c_convertert::name_param_and_continue(
  const clang::ParmVarDecl &,
  std::string &,
  std::string &,
  exprt &)
{
  /*
   * If the name is empty, this is an function definition that we don't
   * need to worry about as the function param's name will be defined
   * when the function is defined, the exprt is filled for the sake of
   * beautification
   */
}

bool clang_c_convertert::get_type(
  const clang::QualType &q_type,
  typet &new_type)
{
  const clang::Type *the_type = q_type.getTypePtrOrNull();
  assert(the_type);
  if (get_type(*the_type, new_type))
    return true;

  if (q_type.isConstQualified())
    new_type.cmt_constant(true);

  if (q_type.isVolatileQualified())
    new_type.cmt_volatile(true);

  if (q_type.isRestrictQualified())
    new_type.restricted(true);

#ifdef ESBMC_CHERI_CLANG
  if (the_type->canCarryProvenance(*ASTContext))
    new_type.can_carry_provenance(true);
#endif

  return false;
}

bool clang_c_convertert::get_type(const clang::Type &the_type, typet &new_type)
{
  switch (the_type.getTypeClass())
  {
  // Builtin types like integer
  case clang::Type::Builtin:
  {
    const clang::BuiltinType &bt =
      static_cast<const clang::BuiltinType &>(the_type);

    if (get_builtin_type(bt, new_type))
      return true;

    break;
  }

  // Types using parenthesis, e.g. int (a);
  case clang::Type::Paren:
  {
    const clang::ParenType &pt =
      static_cast<const clang::ParenType &>(the_type);

    if (get_type(pt.getInnerType(), new_type))
      return true;

    break;
  }

  // Pointer types
  case clang::Type::Pointer:
  {
    const clang::PointerType &pt =
      static_cast<const clang::PointerType &>(the_type);
    const clang::QualType &pointee = pt.getPointeeType();

    typet sub_type;
    if (get_type(pointee, sub_type))
      return true;

    // Special case, pointers to structs/unions/classes must not
    // have a copy of it, but a reference to the type
    get_ref_to_struct_type(sub_type);

#if 0
    // true for pointers that are implemented as CHERI capabilities
    // and _Atomic with capability pointers as the underlying type.
    bool is_cap = pt.isCapabilityPointerType();

    // Whether this type can hold tagged capability values.
    // This is true for capability types that have not been annotated with
    // attr::CHERINoProvenance.
    // In hybrid mode this also returns true for pointer types since they can
    // be converted to capabilities.
    bool can_prov = pt.canCarryProvenance(*ASTContext);

    // true if this type is a CHERI capability type.
    // If \p IncludeIntCap
    // is true this also includes __uintcap_t and __intcap_t, otherwise it will
    // return false for these types. This is useful for cases such as checking
    // the validity of casts where __uintcap_t is not handled the same way as
    // pointers.
    bool IncludeIntCap = true;
    bool is_cheri = pt.isCHERICapabilityType(*ASTContext, IncludeIntCap);
#endif

    new_type = gen_pointer_type(sub_type);
    break;
  }

  // Types adjusted by the semantic engine
  case clang::Type::Decayed:
  {
    const clang::DecayedType &pt =
      static_cast<const clang::DecayedType &>(the_type);

    if (get_type(pt.getDecayedType(), new_type))
      return true;

    break;
  }

  // Array with constant size, e.g., int a[3];
  case clang::Type::ConstantArray:
  {
    const clang::ConstantArrayType &arr =
      static_cast<const clang::ConstantArrayType &>(the_type);

    llvm::APInt val = arr.getSize();
    if (val.getBitWidth() > 64)
    {
      log_error(
        "ESBMC currently does not support integers bigger "
        "than 64 bits");
      return true;
    }

    typet the_type;
    if (get_type(arr.getElementType(), the_type))
      return true;

    new_type = array_typet(
      the_type,
      constant_exprt(
        integer2binary(val.getSExtValue(), bv_width(size_type())),
        integer2string(val.getSExtValue()),
        size_type()));
    break;
  }

  // Array with undefined type, as in function args
  case clang::Type::IncompleteArray:
  {
    const clang::IncompleteArrayType &arr =
      static_cast<const clang::IncompleteArrayType &>(the_type);

    typet sub_type;
    if (get_type(arr.getElementType(), sub_type))
      return true;

    new_type = array_typet(sub_type, gen_one(size_type()));
    break;
  }

  // Array with variable size, e.g., int a[n];
  case clang::Type::VariableArray:
  {
    const clang::VariableArrayType &arr =
      static_cast<const clang::VariableArrayType &>(the_type);

    // If the size expression is null, we assume empty
    if (auto const *s = arr.getSizeExpr())
    {
      exprt size_expr;
      if (get_vla_size(*s, size_expr))
        return true;

      typet subtype;
      if (get_type(arr.getElementType(), subtype))
        return true;

      new_type = array_typet(subtype, size_expr);
    }
    else
      new_type = empty_typet();
    break;
  }

  // Those two here appears when we make a function call, e.g:
  // FunctionNoProto: int x = fun()
  // FunctionProto: int x = fun(a, b)
  case clang::Type::FunctionProto:
  {
    const clang::FunctionProtoType &func =
      static_cast<const clang::FunctionProtoType &>(the_type);

    code_typet type;

    // Return type
    const clang::QualType ret_type = func.getReturnType();

    typet return_type;
    if (get_type(ret_type, return_type))
      return true;

    type.return_type() = return_type;

    for (auto const &ptype : func.getParamTypes())
    {
      typet param_type;
      if (get_type(ptype, param_type))
        return true;

      type.arguments().emplace_back(param_type);
    }

    if (func.isVariadic())
      type.make_ellipsis();

    // A prototype fixes the arity even when it is empty: `int (*)(void)` takes
    // no argument, where an unprototyped `int (*)()` takes any (#40).
    type.set("#prototyped", true);

    new_type = std::move(type);
    break;
  }

  case clang::Type::FunctionNoProto:
  {
    const clang::FunctionNoProtoType &func =
      static_cast<const clang::FunctionNoProtoType &>(the_type);

    code_typet type;

    // Return type
    const clang::QualType ret_type = func.getReturnType();

    typet return_type;
    if (get_type(ret_type, return_type))
      return true;

    type.return_type() = std::move(return_type);

    new_type = std::move(type);
    break;
  }

  // Typedef type definition
  case clang::Type::Typedef:
  {
    const clang::TypedefType &pt =
      static_cast<const clang::TypedefType &>(the_type);

    clang::QualType q_typedef_type =
      pt.getDecl()->getUnderlyingType().getCanonicalType();

    if (get_type(q_typedef_type, new_type))
      return true;

    break;
  }

  case clang::Type::Record:
  {
    /* From the definition: this arm converts a record only while no symbol
     * exists for it yet, so one registered incomplete here stays that way. */
    const clang::RecordDecl &rd = defining_decl(
      *(static_cast<const clang::RecordType &>(the_type)).getDecl());

    std::string id;
    std::string name;
    get_decl_name(rd, name, id);
    symbolt *s = context.find_symbol(id);
    if ((!s) && get_struct_union_class(rd))

      /* record in context if not already there */
      return true;

    /* symbolic type referring to that type */
    new_type = symbol_typet(id);

    break;
  }

  case clang::Type::Enum:
  {
    const clang::EnumType &ent = static_cast<const clang::EnumType &>(the_type);

    clang::QualType q_type = ent.getDecl()->getIntegerType();

    /* The q_type is nil when the enum is just declared but not defined in the
     * translation unit. That case should only happen under a pointer like
     *
     *   enum E (*f)()
     *
     * which should never be dereferencable. Hence, this type won't be used.
     * Hopefully. As it's not standard C, and because this looks fragile, let's
     * print a warning.
     */
    if (!q_type.getTypePtrOrNull())
    {
      log_warning(
        "No definition attached to enum declaration, this is not standard C. "
        "Upstream issue <https://github.com/esbmc/esbmc/issues/1794> tracks "
        "this.");
      new_type = enum_type();
    }
    else if (get_type(q_type, new_type))
      return true;

    break;
  }
#if CLANG_VERSION_MAJOR >= 22
  case clang::Type::PredefinedSugar:
  {
    if (
      get_type(
        *the_type.getLocallyUnqualifiedSingleStepDesugaredType(), new_type))
      return true;
    break;
  }
#else
  case clang::Type::Elaborated:
  {
    const clang::ElaboratedType &et =
      static_cast<const clang::ElaboratedType &>(the_type);

    if (get_type(et.getNamedType(), new_type))
      return true;
    break;
  }
#endif
  case clang::Type::TypeOfExpr:
  {
    const clang::TypeOfExprType &tofe =
      static_cast<const clang::TypeOfExprType &>(the_type);

    if (get_type(tofe.desugar(), new_type))
      return true;

    break;
  }

  case clang::Type::TypeOf:
  {
    const clang::TypeOfType &toft =
      static_cast<const clang::TypeOfType &>(the_type);

    if (get_type(toft.desugar(), new_type))
      return true;

    break;
  }

  case clang::Type::LValueReference:
  {
    const clang::LValueReferenceType &lvrt =
      static_cast<const clang::LValueReferenceType &>(the_type);

    typet sub_type;
    if (get_type(lvrt.getPointeeType(), sub_type))
      return true;

    if (sub_type.is_struct() || sub_type.is_union())
    {
      struct_union_typet t = to_struct_union_type(sub_type);
      sub_type = symbol_typet(tag_prefix + t.tag().as_string());
    }

    /*
     * Note:
     * isConstQualified() checks the parent node qualifier,
     * NOT the child node qualifier, e.g
     * Given
     *  `-LValueReferenceType 0x55555eda3160 'const class Vehicle &'
     *    `-QualType 0x55555eda2b21 'const class Vehicle' const
     * isConstQualified() returns false;
     *
     * Given
     * QualType 0x55555eda3161 'const class Vehicle &const' const
     *  `-LValueReferenceType 0x55555eda3160 'const class Vehicle &'
     * isConstQualified() returns true;
     *
     * So for a const ref, we need to annotate it here
     */
    if (lvrt.getPointeeType().isConstQualified())
      sub_type.cmt_constant(true);

    new_type = gen_pointer_type(sub_type);
    new_type.set("#reference", true);

    break;
  }

  case clang::Type::MacroQualified:
  {
    const clang::MacroQualifiedType &macro =
      static_cast<const clang::MacroQualifiedType &>(the_type);

    if (get_type(macro.desugar(), new_type))
      return true;

    break;
  }

  case clang::Type::Attributed:
  {
    const clang::AttributedType &att =
      static_cast<const clang::AttributedType &>(the_type);

    if (get_type(att.desugar(), new_type))
      return true;

    break;
  }

  case clang::Type::Decltype:
  {
    const clang::DecltypeType &dt =
      static_cast<const clang::DecltypeType &>(the_type);

    if (get_type(dt.getUnderlyingType(), new_type))
      return true;

    break;
  }

  case clang::Type::Atomic:
  {
    const clang::AtomicType &dt =
      static_cast<const clang::AtomicType &>(the_type);

    // FIXME: we need some representation of atomic types in irep2
    if (get_type(dt.getValueType(), new_type))
      return true;

    new_type.set("#atomic", true);
    break;
  }

  case clang::Type::Auto:
  {
    const clang::AutoType &at = static_cast<const clang::AutoType &>(the_type);

    assert(at.isDeduced());
    if (get_type(at.desugar(), new_type))
      return true;

    break;
  }

  // C++17/20 class template argument deduction (CTAD): a class template
  // name written without explicit args resolves through deduction to a
  // concrete specialisation; lower to that specialisation.
  case clang::Type::DeducedTemplateSpecialization:
  {
    const clang::DeducedType &dt =
      static_cast<const clang::DeducedType &>(the_type);
    if (dt.getDeducedType().isNull())
      return true;
    if (get_type(dt.getDeducedType(), new_type))
      return true;
    break;
  }

#if CLANG_VERSION_MAJOR < 14
#  define BITINT_TAG clang::Type::ExtInt
#  define BITINT_TYPE clang::ExtIntType
#else
#  define BITINT_TAG clang::Type::BitInt
#  define BITINT_TYPE clang::BitIntType
#endif
  case BITINT_TAG:
  {
    const BITINT_TYPE &eit = static_cast<const BITINT_TYPE &>(the_type);
    const unsigned n = eit.getNumBits();
    if (eit.isSigned())
      new_type = signedbv_typet(n);
    else
    {
      assert(eit.isUnsigned());
      new_type = unsignedbv_typet(n);
    }

    new_type.set("#extint", true);
    break;
  }
#undef BITINT_TAG
#undef BITINT_TYPE

  // NOTE: some bitshift operations with 'clang::Type::ExtVector' vectors are
  // parsed as this
  //   e.g vsi << 2 becomes ExtVector
  //       vsi << vsi2 becomes Vector
  case clang::Type::ExtVector:
  case clang::Type::Vector:
  {
    const clang::VectorType &vec =
      static_cast<const clang::VectorType &>(the_type);

    typet the_type;
    if (get_type(vec.getElementType(), the_type))
      return true;

    new_type = vector_typet(
      the_type,
      constant_exprt(
        integer2binary(vec.getNumElements(), bv_width(int_type())),
        integer2string(vec.getNumElements()),
        int_type()));
    // A vector is aligned to its size up to a per-target cap, which
    // alignment() cannot derive from the lanes.
    new_type.set(
      "alignment",
      constant_exprt(
        BigInt(ASTContext->getTypeAlignInChars(&vec).getQuantity()),
        size_type()));
    break;
  }

  case clang::Type::Complex:
  {
    const clang::ComplexType &ct =
      static_cast<const clang::ComplexType &>(the_type);
    typet elem_type;
    if (get_type(*ct.getElementType(), elem_type))
      return true;

    complex_typet t;
    t.set_base_type(elem_type);
    // C11 6.2.5p13 gives a complex type its real type's alignment, which the
    // target ABI decides (4 for double in an i386 struct) and alignment()
    // cannot derive from the element.
    t.set(
      "alignment",
      constant_exprt(
        BigInt(ASTContext->getTypeAlignInChars(&ct).getQuantity()),
        size_type()));
    new_type = std::move(t);
    break;
  }

  default:
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    ross << "Conversion of unsupported clang type: \"";
    ross << the_type.getTypeClassName() << "\n";
    the_type.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }

  return false;
}

bool clang_c_convertert::get_builtin_type(
  const clang::BuiltinType &bt,
  typet &new_type)
{
  if (auto it = builtin_types.find(bt.getKind()); it != builtin_types.end())
  {
    new_type = it->second;
    return false;
  }

  std::string c_type;

  switch (bt.getKind())
  {
  case clang::BuiltinType::Void:
    new_type = empty_typet();
    c_type = "void";
    break;

  case clang::BuiltinType::Bool:
    new_type = bool_type();
    c_type = "bool";
    break;

  case clang::BuiltinType::Char_U:
  case clang::BuiltinType::UChar:
    new_type = unsigned_char_type();
    c_type = "unsigned_char";
    break;

  case clang::BuiltinType::WChar_U:
    new_type = unsigned_wchar_type();
    c_type = "unsigned_wchar_t";
    break;

  case clang::BuiltinType::Char8:
    new_type = unsigned_char_type();
    c_type = "char8_t";
    break;

  case clang::BuiltinType::Char16:
    new_type = char16_type();
    c_type = "char16_t";
    break;

  case clang::BuiltinType::Char32:
    new_type = char32_type();
    c_type = "char32_t";
    break;

  case clang::BuiltinType::UShort:
    new_type = unsigned_short_int_type();
    c_type = "unsigned_short";
    break;

  case clang::BuiltinType::UInt:
    new_type = uint_type();
    c_type = "unsigned_int";
    break;

  case clang::BuiltinType::ULong:
    new_type = long_uint_type();
    c_type = "unsigned_long";
    break;

  case clang::BuiltinType::ULongLong:
    new_type = long_long_uint_type();
    c_type = "unsigned_long_long";
    break;

  case clang::BuiltinType::Char_S:
  case clang::BuiltinType::SChar:
    new_type = signed_char_type();
    c_type = "signed_char";
    break;

  case clang::BuiltinType::WChar_S:
    new_type = wchar_type();
    c_type = "wchar_t";
    break;

  case clang::BuiltinType::Short:
    new_type = signed_short_int_type();
    c_type = "signed_short";
    break;

  case clang::BuiltinType::Int:
    new_type = int_type();
    c_type = "signed_int";
    break;

  case clang::BuiltinType::Long:
    new_type = long_int_type();
    c_type = "signed_long";
    break;

  case clang::BuiltinType::LongLong:
    new_type = long_long_int_type();
    c_type = "signed_long_long";
    break;

  case clang::BuiltinType::Float16:
  case clang::BuiltinType::Half:
    new_type = half_float_type();
    c_type = "_Float16";
    break;

  case clang::BuiltinType::BFloat16:
    new_type = bfloat16_type();
    c_type = "__bf16";
    break;

  case clang::BuiltinType::Float:
    new_type = float_type();
    c_type = "float";
    break;

  case clang::BuiltinType::Double:
    new_type = double_type();
    c_type = "double";
    break;

  case clang::BuiltinType::Float128:
  case clang::BuiltinType::LongDouble:
    new_type = long_double_type();
    c_type = "long_double";
    break;

  case clang::BuiltinType::Int128:
    new_type = int128_type();
    c_type = "__int128";
    break;

  case clang::BuiltinType::UInt128:
    // Various simplification / big-int related things use uint64_t's...
    new_type = uint128_type();
    c_type = "__uint128";
    break;

  case clang::BuiltinType::NullPtr:
    new_type = pointer_type();
    c_type = "uintptr_t";
    break;

#ifdef ESBMC_CHERI_CLANG
  case clang::BuiltinType::IntCap:
    new_type = intcap_typet();
    c_type = "__intcap";
    break;

  case clang::BuiltinType::UIntCap:
    new_type = uintcap_typet();
    c_type = "unsigned __intcap";
    break;
#endif

  case clang::BuiltinType::BoundMember:
    new_type = ptrmem_typet();
    c_type = "_ptrmem";
    break;

    // ARM SVE (Scalable Vector Extension) types.
    // Mapped to fixed-size ESBMC vector types using the minimum SVE vector
    // length (128-bit). xN variants multiply the element count by N.
#define SVE_VEC(elem, n_elems)                                                 \
  vector_typet(                                                                \
    elem,                                                                      \
    constant_exprt(                                                            \
      integer2binary(n_elems, bv_width(int_type())),                           \
      integer2string(n_elems),                                                 \
      int_type()))

  case clang::BuiltinType::SveInt8:
    new_type = SVE_VEC(signedbv_typet(8), 16);
    c_type = "__SVInt8_t";
    break;
  case clang::BuiltinType::SveInt8x2:
    new_type = SVE_VEC(signedbv_typet(8), 32);
    c_type = "__clang_svint8x2_t";
    break;
  case clang::BuiltinType::SveInt8x3:
    new_type = SVE_VEC(signedbv_typet(8), 48);
    c_type = "__clang_svint8x3_t";
    break;
  case clang::BuiltinType::SveInt8x4:
    new_type = SVE_VEC(signedbv_typet(8), 64);
    c_type = "__clang_svint8x4_t";
    break;

  case clang::BuiltinType::SveInt16:
    new_type = SVE_VEC(signedbv_typet(16), 8);
    c_type = "__SVInt16_t";
    break;
  case clang::BuiltinType::SveInt16x2:
    new_type = SVE_VEC(signedbv_typet(16), 16);
    c_type = "__clang_svint16x2_t";
    break;
  case clang::BuiltinType::SveInt16x3:
    new_type = SVE_VEC(signedbv_typet(16), 24);
    c_type = "__clang_svint16x3_t";
    break;
  case clang::BuiltinType::SveInt16x4:
    new_type = SVE_VEC(signedbv_typet(16), 32);
    c_type = "__clang_svint16x4_t";
    break;

  case clang::BuiltinType::SveInt32:
    new_type = SVE_VEC(signedbv_typet(32), 4);
    c_type = "__SVInt32_t";
    break;
  case clang::BuiltinType::SveInt32x2:
    new_type = SVE_VEC(signedbv_typet(32), 8);
    c_type = "__clang_svint32x2_t";
    break;
  case clang::BuiltinType::SveInt32x3:
    new_type = SVE_VEC(signedbv_typet(32), 12);
    c_type = "__clang_svint32x3_t";
    break;
  case clang::BuiltinType::SveInt32x4:
    new_type = SVE_VEC(signedbv_typet(32), 16);
    c_type = "__clang_svint32x4_t";
    break;

  case clang::BuiltinType::SveInt64:
    new_type = SVE_VEC(signedbv_typet(64), 2);
    c_type = "__SVInt64_t";
    break;
  case clang::BuiltinType::SveInt64x2:
    new_type = SVE_VEC(signedbv_typet(64), 4);
    c_type = "__clang_svint64x2_t";
    break;
  case clang::BuiltinType::SveInt64x3:
    new_type = SVE_VEC(signedbv_typet(64), 6);
    c_type = "__clang_svint64x3_t";
    break;
  case clang::BuiltinType::SveInt64x4:
    new_type = SVE_VEC(signedbv_typet(64), 8);
    c_type = "__clang_svint64x4_t";
    break;

  case clang::BuiltinType::SveUint8:
    new_type = SVE_VEC(unsignedbv_typet(8), 16);
    c_type = "__SVUint8_t";
    break;
  case clang::BuiltinType::SveUint8x2:
    new_type = SVE_VEC(unsignedbv_typet(8), 32);
    c_type = "__clang_svuint8x2_t";
    break;
  case clang::BuiltinType::SveUint8x3:
    new_type = SVE_VEC(unsignedbv_typet(8), 48);
    c_type = "__clang_svuint8x3_t";
    break;
  case clang::BuiltinType::SveUint8x4:
    new_type = SVE_VEC(unsignedbv_typet(8), 64);
    c_type = "__clang_svuint8x4_t";
    break;
#if LLVM_VERSION_MAJOR >= 20
  /* Storage-only in clang: no arithmetic and no conversions are accepted on
   * it, so the width is all a model needs. */
  case clang::BuiltinType::MFloat8:
    new_type = unsignedbv_typet(8);
    c_type = "__mfp8";
    break;
  case clang::BuiltinType::SveMFloat8:
    new_type = SVE_VEC(unsignedbv_typet(8), 16);
    c_type = "__SVMfloat8_t";
    break;
  case clang::BuiltinType::SveMFloat8x2:
    new_type = SVE_VEC(unsignedbv_typet(8), 32);
    c_type = "__clang_svmfloat8x2_t";
    break;
  case clang::BuiltinType::SveMFloat8x3:
    new_type = SVE_VEC(unsignedbv_typet(8), 48);
    c_type = "__clang_svmfloat8x3_t";
    break;
  case clang::BuiltinType::SveMFloat8x4:
    new_type = SVE_VEC(unsignedbv_typet(8), 64);
    c_type = "__clang_svmfloat8x4_t";
    break;
#endif

  case clang::BuiltinType::SveUint16:
    new_type = SVE_VEC(unsignedbv_typet(16), 8);
    c_type = "__SVUint16_t";
    break;
  case clang::BuiltinType::SveUint16x2:
    new_type = SVE_VEC(unsignedbv_typet(16), 16);
    c_type = "__clang_svuint16x2_t";
    break;
  case clang::BuiltinType::SveUint16x3:
    new_type = SVE_VEC(unsignedbv_typet(16), 24);
    c_type = "__clang_svuint16x3_t";
    break;
  case clang::BuiltinType::SveUint16x4:
    new_type = SVE_VEC(unsignedbv_typet(16), 32);
    c_type = "__clang_svuint16x4_t";
    break;

  case clang::BuiltinType::SveUint32:
    new_type = SVE_VEC(unsignedbv_typet(32), 4);
    c_type = "__SVUint32_t";
    break;
  case clang::BuiltinType::SveUint32x2:
    new_type = SVE_VEC(unsignedbv_typet(32), 8);
    c_type = "__clang_svuint32x2_t";
    break;
  case clang::BuiltinType::SveUint32x3:
    new_type = SVE_VEC(unsignedbv_typet(32), 12);
    c_type = "__clang_svuint32x3_t";
    break;
  case clang::BuiltinType::SveUint32x4:
    new_type = SVE_VEC(unsignedbv_typet(32), 16);
    c_type = "__clang_svuint32x4_t";
    break;

  case clang::BuiltinType::SveUint64:
    new_type = SVE_VEC(unsignedbv_typet(64), 2);
    c_type = "__SVUint64_t";
    break;
  case clang::BuiltinType::SveUint64x2:
    new_type = SVE_VEC(unsignedbv_typet(64), 4);
    c_type = "__clang_svuint64x2_t";
    break;
  case clang::BuiltinType::SveUint64x3:
    new_type = SVE_VEC(unsignedbv_typet(64), 6);
    c_type = "__clang_svuint64x3_t";
    break;
  case clang::BuiltinType::SveUint64x4:
    new_type = SVE_VEC(unsignedbv_typet(64), 8);
    c_type = "__clang_svuint64x4_t";
    break;

  case clang::BuiltinType::SveFloat16:
    new_type = SVE_VEC(half_float_type(), 8);
    c_type = "__SVFloat16_t";
    break;
  case clang::BuiltinType::SveFloat16x2:
    new_type = SVE_VEC(half_float_type(), 16);
    c_type = "__clang_svfloat16x2_t";
    break;
  case clang::BuiltinType::SveFloat16x3:
    new_type = SVE_VEC(half_float_type(), 24);
    c_type = "__clang_svfloat16x3_t";
    break;
  case clang::BuiltinType::SveFloat16x4:
    new_type = SVE_VEC(half_float_type(), 32);
    c_type = "__clang_svfloat16x4_t";
    break;

  case clang::BuiltinType::SveBFloat16:
    new_type = SVE_VEC(bfloat16_type(), 8);
    c_type = "__SVBfloat16_t";
    break;
  case clang::BuiltinType::SveBFloat16x2:
    new_type = SVE_VEC(bfloat16_type(), 16);
    c_type = "__clang_svbfloat16x2_t";
    break;
  case clang::BuiltinType::SveBFloat16x3:
    new_type = SVE_VEC(bfloat16_type(), 24);
    c_type = "__clang_svbfloat16x3_t";
    break;
  case clang::BuiltinType::SveBFloat16x4:
    new_type = SVE_VEC(bfloat16_type(), 32);
    c_type = "__clang_svbfloat16x4_t";
    break;

  case clang::BuiltinType::SveFloat32:
    new_type = SVE_VEC(float_type(), 4);
    c_type = "__SVFloat32_t";
    break;
  case clang::BuiltinType::SveFloat32x2:
    new_type = SVE_VEC(float_type(), 8);
    c_type = "__clang_svfloat32x2_t";
    break;
  case clang::BuiltinType::SveFloat32x3:
    new_type = SVE_VEC(float_type(), 12);
    c_type = "__clang_svfloat32x3_t";
    break;
  case clang::BuiltinType::SveFloat32x4:
    new_type = SVE_VEC(float_type(), 16);
    c_type = "__clang_svfloat32x4_t";
    break;

  case clang::BuiltinType::SveFloat64:
    new_type = SVE_VEC(double_type(), 2);
    c_type = "__SVFloat64_t";
    break;
  case clang::BuiltinType::SveFloat64x2:
    new_type = SVE_VEC(double_type(), 4);
    c_type = "__clang_svfloat64x2_t";
    break;
  case clang::BuiltinType::SveFloat64x3:
    new_type = SVE_VEC(double_type(), 6);
    c_type = "__clang_svfloat64x3_t";
    break;
  case clang::BuiltinType::SveFloat64x4:
    new_type = SVE_VEC(double_type(), 8);
    c_type = "__clang_svfloat64x4_t";
    break;

  case clang::BuiltinType::SveBool:
    new_type = SVE_VEC(bool_type(), 16);
    c_type = "__SVBool_t";
    break;
#if LLVM_VERSION_MAJOR >= 17
  case clang::BuiltinType::SveBoolx2:
    new_type = SVE_VEC(bool_type(), 32);
    c_type = "__clang_svboolx2_t";
    break;
  case clang::BuiltinType::SveBoolx4:
    new_type = SVE_VEC(bool_type(), 64);
    c_type = "__clang_svboolx4_t";
    break;
  case clang::BuiltinType::SveCount:
    new_type = unsignedbv_typet(64);
    c_type = "__SVCount_t";
    break;
#endif

#undef SVE_VEC

  default:
  {
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);

    ross << "Unrecognized clang builtin type "
         << bt.getName(clang::PrintingPolicy(clang::LangOptions())).str()
         << "\n";
    bt.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }
  }

  new_type.cpp_type(c_type);
  builtin_types.emplace(bt.getKind(), new_type);
  return false;
}

bool clang_c_convertert::wrap_bitfield_type_if_needed(
  const clang::FieldDecl &fd,
  typet &t)
{
  if (!fd.isBitField())
    return false;

  typet bitfield_type;
  if (get_bitfield_type(fd, t, bitfield_type))
    return true;
  t.swap(bitfield_type);
  return false;
}

void clang_c_convertert::size_flexible_array_member(
  const clang::ValueDecl &vd,
  typet &t)
{
  if (llvm::isa<clang::FieldDecl>(vd) && vd.getType()->isIncompleteArrayType())
    to_array_type(t).size() = gen_zero(size_type());
}

bool clang_c_convertert::get_flexible_object(
  const clang::VarDecl &vd,
  exprt &object)
{
  object.make_nil();
  const clang::VarDecl *definition = nullptr;
  const clang::Expr *const init = vd.getAnyInitializer(definition);
  if (
    init == nullptr || init->isValueDependent() ||
    !definition->hasFlexibleArrayInit(*ASTContext))
    return false;

  const auto &list = llvm::cast<clang::InitListExpr>(*init->IgnoreParens());
  typet elements;
  typet type;
  if (
    get_type(list.getInit(list.getNumInits() - 1)->getType(), elements) ||
    get_type(vd.getType(), type))
    return true;

  std::string id;
  std::string name;
  get_decl_name(vd, name, id);
  type = get_complete_type(type, ns);
  // Padding may already follow the member.
  struct_union_typet::componentst &components =
    to_struct_type(type).components();
  std::find_if(
    components.rbegin(),
    components.rend(),
    [](const struct_union_typet::componentt &c) { return !c.get_is_padding(); })
    ->type() = elements;
  object = symbol_exprt(id, type);
  object.name(name);
  return false;
}

bool clang_c_convertert::convert_initializer_type(
  const clang::VarDecl &vd,
  const typet &type,
  symbolt &symbol,
  exprt &value)
{
  exprt object;
  if (get_flexible_object(vd, object))
    return true;
  if (object.is_nil())
  {
    gen_typecast(ns, value, type);
    return false;
  }
  symbol.set_type(object.type());
  value.type() = object.type();
  return false;
}

bool clang_c_convertert::get_bitfield_type(
  const clang::FieldDecl &fd,
  const typet &orig_type,
  typet &new_type)
{
  /* According to the C standard, the bitfield width shall be an integer
   * constant expression (C11 6.7.2.1/4), which the compiler can evaluate
   * (C11 6.6/2) */
  clang::Expr::EvalResult result;
  if (!fd.getBitWidth()->EvaluateAsInt(result, *ASTContext))
  {
    log_error("Clang could not calculate bitfield width");
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    fd.getBitWidth()->dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }

  /* TODO: remove this recursive call. `width` is not used. However, there
   * are side-effects that cause re-ordering in the GOTO for pthread_lib.c
   * and that also negatively affect Boolector run times, see #764. These
   * should be investigated before removing it. */
  exprt width;
  if (get_expr(*fd.getBitWidth(), width))
    return true;

  new_type = orig_type;
  // A `bool` bitfield migrates to unsignedbv[N] (a bool has no fixed width the
  // narrowing can key on), but its legacy id stays "bool", so gen_typecast_bool
  // treats a read as already-bool and skips the cast -- leaving a non-bool
  // operand in an &&/||/if that trips a goto-check type assertion. Base the
  // bitfield on an unsigned bitvector, as integer bitfields already are, so the
  // boolean-context coercion inserts the cast; the migrated type is unchanged
  // (#6304).
  if (new_type.id() == "bool")
    new_type.id("unsignedbv");
  new_type.width(result.Val.getInt().getSExtValue());
  new_type.set("#bitfield", true);
  new_type.subtype() = orig_type;
  return false;
}

bool clang_c_convertert::get_array_filler(
  const clang::InitListExpr &init,
  exprt &filler)
{
  filler.make_nil();
  const clang::Expr *e = init.getArrayFiller();
  if (e == nullptr || llvm::isa<clang::ImplicitValueInitExpr>(e))
    return false;

  // Value-initialising a class whose default constructor is trivial zeroes it
  // ([dcl.init]/8).
  if (
    const auto *ce = llvm::dyn_cast<clang::CXXConstructExpr>(e);
    ce && ce->getConstructor()->isTrivial())
    return false;

  return get_expr(*e, filler);
}

// Flatten Clang's InitListExpr for a struct into a linear sequence of exprt
// that matches ESBMC's flat component layout.
//
// In C++17/20, aggregate-initializing a derived struct `struct D : B { ... }`
// produces an InitListExpr where the first sub-expressions are themselves
// InitListExprs (or CXXConstructExprs) for each base-class sub-object. ESBMC's
// IR instead pulls all base-class components into D's own component list (see
// get_base_components_methods). This helper recursively expands base-class
// sub-object entries so that the resulting flat vector is element-for-element
// with ESBMC's component list.
//
// For a CXXConstructExpr base (e.g. from `Derived d{}`), the expression is
// converted once and each of its non-bitfield fields is pushed as a
// member_exprt, keeping types aligned without duplication.
//
// Note: get_base_components_methods walks the base_map ancestors first, so for
// multiple inheritance the component order interleaves each base's ancestors
// ahead of it. Single inheritance (the common case) is unaffected.
bool clang_c_convertert::get_base_flattened_inits(
  const clang::InitListExpr &init,
  std::vector<exprt> &flat)
{
  const auto *cxxrd = init.getType()->getAsCXXRecordDecl();

  // Under the nested base-subobject layout the derived struct carries one
  // "@base@<id>" component per direct base, so a base initializer maps to a
  // single element and must NOT be expanded into the base's fields (which is
  // what the legacy flattened layout required). Detect the layout from the
  // converted struct type. See #1866, #3894.
  bool nested_layout = false;
  if (cxxrd && cxxrd->getNumBases() != 0)
  {
    typet derived_t;
    if (!get_type(init.getType(), derived_t))
    {
      const typet &followed = ns.follow(derived_t);
      if (followed.is_struct())
        for (const auto &c : to_struct_type(followed).components())
          if (c.get_bool("is_base_subobject"))
          {
            nested_layout = true;
            break;
          }
    }
  }

  if (!cxxrd || cxxrd->getNumBases() == 0 || nested_layout)
  {
    for (unsigned j = 0, n = init.getNumInits(); j < n; ++j)
    {
      exprt val;
      if (get_list_element(elided_copy_source(*init.getInit(j)), val))
        return true;
      flat.push_back(std::move(val));
    }
    return false;
  }

  for (unsigned j = 0, n = init.getNumInits(); j < n; ++j)
  {
    const clang::Expr *e = init.getInit(j);
    const clang::Type *etype = e->getType().getCanonicalType().getTypePtr();
    bool is_base =
      llvm::any_of(cxxrd->bases(), [&](const clang::CXXBaseSpecifier &base) {
        return base.getType().getCanonicalType().getTypePtr() == etype;
      });
    if (is_base)
    {
      if (const auto *nested = llvm::dyn_cast<clang::InitListExpr>(e))
      {
        if (get_base_flattened_inits(*nested, flat))
          return true;
        continue;
      }
      // CXXConstructExpr base initializer (e.g. from `Derived d{}`): convert
      // once and expand each field as a member_exprt so types stay aligned.
      exprt base_expr;
      if (get_expr(*e, base_expr))
        return true;
      for (const auto &field :
           to_struct_type(ns.follow(base_expr.type())).components())
        if (!field.get_is_unnamed_bitfield())
          flat.push_back(member_exprt(base_expr, field.name(), field.type()));
      continue;
    }
    exprt val;
    if (get_list_element(elided_copy_source(*e), val))
      return true;
    flat.push_back(std::move(val));
  }
  return false;
}

/// Whether @p init is written with a GNU range designator, `[a ... b] = v`.
static bool has_range_designator(const clang::InitListExpr &init)
{
  const clang::InitListExpr *written = init.getSyntacticForm();
  for (unsigned j = 0, n = written ? written->getNumInits() : 0; j < n; ++j)
  {
    const auto *d =
      llvm::dyn_cast_or_null<clang::DesignatedInitExpr>(written->getInit(j));
    if (d && llvm::any_of(d->designators(), [](const auto &designator) {
          return designator.isArrayRangeDesignator();
        }))
      return true;
  }
  return false;
}

static void count_list_elements(
  const clang::InitListExpr &init,
  std::unordered_map<const clang::Expr *, unsigned> &uses)
{
  for (unsigned j = 0, n = init.getNumInits(); j < n; ++j)
  {
    const clang::Expr *e = init.getInit(j);
    const auto *list = llvm::dyn_cast<clang::InitListExpr>(e);
    if (++uses[e] == 1 && list)
      count_list_elements(*list, uses);
  }
}

/// GCC evaluates a range designator's value once and copies it to each element
/// of the range (GCC manual, "Designated Inits"), but clang gives each element
/// the same node, nested lists' elements included. So while @p init's
/// elements are converted, a side-effecting node several of them share is
/// bound to a local by get_list_element (#13727).
bool clang_c_convertert::get_list_inits(
  const clang::InitListExpr &init,
  std::vector<exprt> &flat)
{
  // The local is declared before the enclosing statement, as a compound
  // literal's is; without a block there is none, and each use runs the node.
  std::unordered_map<const clang::Expr *, unsigned> uses;
  if (current_block && has_range_designator(init))
    count_list_elements(init, uses);

  std::vector<const clang::Expr *> shared;
  for (const auto &[e, n] : uses)
  {
    if (n == 1 || !e->HasSideEffects(*ASTContext))
      continue;
    const clang::Expr *key = &elided_copy_source(*e);
    if (range_init_values.emplace(key, nil_exprt()).second)
      shared.push_back(key);
  }

  const bool failed = get_base_flattened_inits(init, flat);
  for (const clang::Expr *key : shared)
    range_init_values.erase(key);
  return failed;
}

/// Convert @p init, an element of an initializer list. If get_list_inits
/// found it shared, its first use assigns its value to a local and every use
/// reads that local.
bool clang_c_convertert::get_list_element(
  const clang::Expr &init,
  exprt &new_expr)
{
  auto shared = range_init_values.find(&init);
  if (shared == range_init_values.end())
    return get_expr(init, new_expr);

  // A reference into the map survives the insertions of nested lists.
  exprt &local = shared->second;
  if (local.is_not_nil())
  {
    new_expr = local;
    return false;
  }

  exprt value;
  if (get_expr(init, value))
    return true;

  locationt location;
  get_start_location_from_stmt(init, location);
  const std::string path = location.file().as_string();
  const typet &t = value.type();
  symbolt &sym = anon_symbol.new_symbol(
    context, t, path + ":" + location.get_line().as_string() + "$range-init$");
  get_default_symbol(
    sym, get_modulename_from_path(path), t, sym.name, sym.id, location);
  sym.file_local = true;
  sym.lvalue = true;
  local = symbol_expr(sym);

  code_declt decl(local);
  decl.location() = std::move(location);
  current_block->operands().push_back(decl);

  side_effect_exprt assign("assign", t);
  assign.copy_to_operands(local, value);
  new_expr = exprt("comma", t);
  new_expr.copy_to_operands(assign, local);
  return false;
}

/// Report an initializer list none of get_expr's arms models. Reported and not
/// asserted: an assertion aborts the process, leaving the user without a
/// diagnostic, a source location or a verdict (#7643).
bool clang_c_convertert::report_unsupported_init_list(
  const clang::InitListExpr &init_stmt)
{
  locationt location;
  get_start_location_from_stmt(init_stmt, location);

  std::ostringstream oss;
  llvm::raw_os_ostream ross(oss);
  enable_ast_dump_colors(ross, *ASTContext);
  ross << "Conversion of unsupported initializer list of type \""
       << init_stmt.getType().getAsString() << "\" with "
       << init_stmt.getNumInits() << " initializer(s) at "
       << location.as_string() << "\n";
  init_stmt.dump(ross, *ASTContext);
  ross.flush();
  log_error("{}", oss.str());
  return true;
}

/// clang 20's arm_neon.h passes vceqz, vcgtz and vcltz the code of the
/// unsigned mask they return, the same for vceqzq_f32, vceqzq_s32 and
/// vceqzq_u32, and clang's codegen takes the lane type from the cast around
/// the operand; clang 22's passes the lane type itself. Take it from the cast,
/// so that neon.c compares a float or signed lane as one.
void clang_c_convertert::set_neon_compare_zero_lane_type(
  const clang::CallExpr &call,
  side_effect_expr_function_callt &expr)
{
  static const llvm::Regex compare_zero("^__builtin_neon_vc(eq|gt|lt)zq?_v$");
  const clang::FunctionDecl *fd = call.getDirectCallee();
  if (!fd || !fd->getBuiltinID() || !compare_zero.match(fd->getName()))
    return;

  const auto *cast = llvm::dyn_cast<clang::ExplicitCastExpr>(
    call.getArg(0)->IgnoreParenImpCasts());
  const clang::VectorType *vt = cast ? cast->getSubExpr()
                                         ->IgnoreParenImpCasts()
                                         ->getType()
                                         ->getAs<clang::VectorType>()
                                     : nullptr;
  if (!vt)
    return;

  // NeonTypeFlags: Int8-Int64 are 0-3, Float32 9, Float64 10; 0x20 is quad.
  const clang::QualType lane = vt->getElementType();
  const uint64_t bits = ASTContext->getTypeSize(lane);
  unsigned code;
  if (lane->isRealFloatingType() && bits >= 32)
    code = bits == 32 ? 9 : 10;
  else if (lane->isSignedIntegerType())
    code = llvm::Log2_64(bits / 8);
  else
    return;
  if (ASTContext->getTypeSize(clang::QualType(vt, 0)) == 128)
    code |= 0x20;

  exprt &type_code = expr.arguments().back();
  type_code = from_integer(code, type_code.type());
}

bool clang_c_convertert::get_scoped_body(
  const clang::Stmt &body,
  exprt &new_expr)
{
  if (llvm::isa<clang::CompoundStmt>(&body))
    return get_expr(body, new_expr);

  code_blockt block;
  code_blockt *old_block = current_block;
  current_block = &block;
  const bool failed = get_expr(body, new_expr);
  current_block = old_block;
  if (failed)
    return true;

  if (block.operands().empty())
    return false;

  convert_expression_to_code(new_expr);
  block.operands().push_back(new_expr);
  locationt location_end;
  get_final_location_from_stmt(body, location_end);
  block.end_location(location_end);
  new_expr = std::move(block);
  return false;
}

bool clang_c_convertert::get_expr(const clang::Stmt &stmt, exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(stmt, location);

  switch (stmt.getStmtClass())
  {
  /* The following enum values are the the expr of a program,
   * defined on the Expr class */

  // Objects that are implicit defined on the code syntax.
  // One example is the gcc ternary operator, which can be:
  // _Bool a = 1 ? : 0; is equivalent to _Bool a = 1 ? 1 : 0;
  // The 'then' expr is an opaque value equal to the ternary's
  // condition
  case clang::Stmt::OpaqueValueExprClass:
  {
    const clang::OpaqueValueExpr &opaque_expr =
      static_cast<const clang::OpaqueValueExpr &>(stmt);

    if (!opaque_expr.getSourceExpr() && catch_parameter)
    {
      new_expr = *catch_parameter;
      break;
    }

    if (get_expr(*opaque_expr.getSourceExpr(), new_expr))
      return true;

    break;
  }

  // Reference to a declared object, such as functions or variables
  case clang::Stmt::DeclRefExprClass:
  {
    const clang::DeclRefExpr &decl =
      static_cast<const clang::DeclRefExpr &>(stmt);

    const clang::Decl &dcl = static_cast<const clang::Decl &>(*decl.getDecl());

    // pull in the type that is used to qualify the decl. This is needed so that
    // `C<0>::f()` where `C<0>` is a template specialization and `f` is a static
    // member function works correctly when `C<0>::f` is the only use of `C<0>`.
    // When parsing the template `C` we do not parse the specializations, so
    // there is no other code that could parse the type of `C<0>`. (Yes, clang
    // allows us to get all specializations of a template, but that leads to
    // other problems. See #1782 or #2284)

    if (const auto nns = decl.getQualifier())
    {
#if CLANG_VERSION_MAJOR >= 22
      // Clang 22's NestedNameSpecifier::getAsType() asserts on non-Type
      // qualifiers (e.g. namespaces), so check the kind first.
      if (nns.getKind() == clang::NestedNameSpecifier::Kind::Type)
      {
        const auto *const type = nns.getAsType();
        assert(!nns.isDependent());
#else
      if (const auto type = nns->getAsType())
      {
        assert(!nns->isDependent());
#endif
        typet ignored;
        if (get_type(*type, ignored))
          return true;
      }
    }

    if (get_decl_ref(dcl, new_expr))
      return true;

    break;
  }

  // Predefined MACROS as __func__ or __PRETTY_FUNCTION__
  case clang::Stmt::PredefinedExprClass:
  {
    const clang::PredefinedExpr &pred_expr =
      static_cast<const clang::PredefinedExpr &>(stmt);

    if (convert_string_literal(*pred_expr.getFunctionName(), new_expr))
      return true;

    break;
  }

  // An integer value
  case clang::Stmt::IntegerLiteralClass:
  {
    const clang::IntegerLiteral &integer_literal =
      static_cast<const clang::IntegerLiteral &>(stmt);

    if (convert_integer_literal(integer_literal, new_expr))
      return true;

    break;
  }

  // A character such 'a'
  case clang::Stmt::CharacterLiteralClass:
  {
    const clang::CharacterLiteral &char_literal =
      static_cast<const clang::CharacterLiteral &>(stmt);

    if (convert_character_literal(char_literal, new_expr))
      return true;

    break;
  }

  // C23 6.4.4.5: true and false are predefined constants, which clang models
  // with the same node it uses for the C++ keywords.
  case clang::Stmt::CXXBoolLiteralExprClass:
  {
    const clang::CXXBoolLiteralExpr &bool_literal =
      static_cast<const clang::CXXBoolLiteralExpr &>(stmt);

    if (bool_literal.getValue())
      new_expr = true_exprt();
    else
      new_expr = false_exprt();

    break;
  }

  // A float value
  case clang::Stmt::FloatingLiteralClass:
  {
    const clang::FloatingLiteral &floating_literal =
      static_cast<const clang::FloatingLiteral &>(stmt);

    if (convert_float_literal(floating_literal, new_expr))
      return true;

    break;
  }

  // A string
  case clang::Stmt::StringLiteralClass:
  {
    const clang::StringLiteral &string_literal =
      static_cast<const clang::StringLiteral &>(stmt);

    if (convert_string_literal(string_literal, new_expr))
      return true;

    break;
  }

  case clang::Stmt::ImaginaryLiteralClass:
  {
    const clang::ImaginaryLiteral &il =
      static_cast<const clang::ImaginaryLiteral &>(stmt);

    typet complex_type;
    if (get_type(il.getType(), complex_type))
      return true;

    exprt imag_val;
    if (get_expr(*il.getSubExpr(), imag_val))
      return true;

    const typet &elem_type = to_complex_type(complex_type).base_type();

    gen_typecast(ns, imag_val, elem_type);

    struct_exprt complex_expr(complex_type);
    complex_expr.operands().push_back(gen_zero(elem_type));
    complex_expr.operands().push_back(imag_val);
    new_expr = std::move(complex_expr);

    break;
  }

  // This is an expr surrounded by parenthesis, we'll ignore it for
  // now, and check its subexpression
  case clang::Stmt::ParenExprClass:
  {
    const clang::ParenExpr &p = static_cast<const clang::ParenExpr &>(stmt);

    if (get_expr(*p.getSubExpr(), new_expr))
      return true;

    // A parenthesised ternary keeps the location of its ? (#9883).
    if (llvm::isa<clang::ConditionalOperator>(p.getSubExpr()->IgnoreParens()))
      return false;

    break;
  }

  // An unary operator such as +a, -a, *a or &a
  case clang::Stmt::UnaryOperatorClass:
  {
    const clang::UnaryOperator &uniop =
      static_cast<const clang::UnaryOperator &>(stmt);

    if (get_unary_operator_expr(uniop, new_expr))
      return true;

    break;
  }

  // An array subscript operation, such as a[1]
  case clang::Stmt::ArraySubscriptExprClass:
  {
    const clang::ArraySubscriptExpr &arr =
      static_cast<const clang::ArraySubscriptExpr &>(stmt);

    typet t;
    if (get_type(arr.getType(), t))
      return true;

    exprt array;
    if (get_expr(*arr.getBase(), array))
      return true;

    exprt pos;
    if (get_expr(*arr.getIdx(), pos))
      return true;

    new_expr = index_exprt(array, pos, t);
    break;
  }

  // Support for __builtin_offsetof();
  case clang::Stmt::OffsetOfExprClass:
  {
    const clang::OffsetOfExpr &offset =
      static_cast<const clang::OffsetOfExpr &>(stmt);

    // Use clang to calculate offsetof
    clang::Expr::EvalResult result;
    if (offset.EvaluateAsInt(result, *ASTContext))
    {
      new_expr = constant_exprt(
        integer2binary(
          result.Val.getInt().getSExtValue(), bv_width(size_type())),
        integer2string(result.Val.getInt().getSExtValue()),
        size_type());
    }
    else
    {
      /* Clang failed, i.e., a dynamic offsetof, something like
       * offsetof(struct S, member[idx]). We're building the equivalent of
       * `(size_t)&((struct S *)0)->member[idx]`. Details below. */

      /* TODO: It would be good to put the expression we're constructing here
       *       into compute_pointer_offset(), e.g., already in the adjuster.
       *       However, that would require the migrate_namespace_lookup to be
       *       setup correctly. Modelling it as pointer_offset expression would
       *       be throwing away the information that the value-set of this
       *       pointer expression is effectively a singleton with constant
       *       address zero. */

      unsigned n = offset.getNumComponents();
      assert(n > 0);

      const clang::TypeSourceInfo *ti = offset.getTypeSourceInfo();
      const clang::QualType q_type = ti->getType();
      typet base;
      if (get_type(q_type, base))
        return true;

      /* start by building the expression e := *(base *)0 */
      exprt e = constant_exprt(
        integer2binary(0, bv_width(size_type())),
        integer2string(0),
        size_type());
      e = typecast_exprt(e, pointer_typet(base));
      e = dereference_exprt(e, e.type());

      /* process the list comprised of member, index, and base-class accesses */
      for (unsigned i = 0; i < n; i++)
      {
        const clang::OffsetOfNode &o = offset.getComponent(i);
        switch (o.getKind())
        {
        case clang::OffsetOfNode::Array:
        {
          const clang::Expr *cidx = offset.getIndexExpr(o.getArrayExprIndex());
          exprt idx;
          if (get_expr(*cidx, idx))
            return true;
          e = index_exprt(e, idx);
          break;
        }
        case clang::OffsetOfNode::Field:
        {
          const clang::FieldDecl *fd = o.getField();
          exprt comp;
          if (get_decl(*fd, comp))
            return true;
          e = member_exprt(e, comp.name(), comp.type());
          break;
        }
        case clang::OffsetOfNode::Identifier:
        {
          const clang::IdentifierInfo *fii = o.getFieldName();
          e = member_exprt(e, irep_idt(fii->getNameStart()));
          break;
        }
        case clang::OffsetOfNode::Base: /* TODO */
          log_error("offsetof() on base class members not implemented");
          abort();
        }
      }

      /* finally, the result is (size_t)&e */
      e = address_of_exprt(e);
      e = typecast_exprt(e, size_type());
      new_expr = std::move(e);
    }

    break;
  }

  case clang::Stmt::UnaryExprOrTypeTraitExprClass:
  {
    const clang::UnaryExprOrTypeTraitExpr &unary =
      static_cast<const clang::UnaryExprOrTypeTraitExpr &>(stmt);

    if (unary.getKind() == clang::UETT_SizeOf)
    {
      // Emit a `sizeof` node carrying the measured type T as the type of its
      // first operand (a type_exprt), and — when clang can evaluate it — the
      // authoritative byte-size constant as a second operand. Using clang's
      // value rather than recomputing it from T keeps flexible-array-members,
      // bitfields and friends in agreement with the source. VLAs leave the
      // value operand off; adjust_sizeof fills it in with a namespace. This
      // replaces the legacy sizeof-type side channel (esbmc/esbmc#5337).
      typet measured;
      if (get_type(unary.getTypeOfArgument(), measured))
        return true;

      if (measured.is_struct() || measured.is_union())
      {
        struct_union_typet t = to_struct_union_type(measured);
        measured = symbol_typet(tag_prefix + t.tag().as_string());
      }

      exprt sizeof_expr("sizeof", size_type());
      sizeof_expr.copy_to_operands(type_exprt(measured));

      clang::Expr::EvalResult result;
      if (unary.EvaluateAsInt(result, *ASTContext))
        sizeof_expr.copy_to_operands(constant_exprt(
          integer2binary(
            result.Val.getInt().getZExtValue(), bv_width(size_type())),
          integer2string(result.Val.getInt().getZExtValue()),
          size_type()));

      // C17 6.5.3.4p2: an operand of variable length array type is evaluated.
      // Only a side-effecting one is kept, and only its address, as clang's
      // codegen does: the array itself is never read, so `sizeof *p` checks
      // no dereference of p.
      if (
        !unary.isArgumentType() &&
        unary.getTypeOfArgument()->isVariableArrayType() &&
        unary.getArgumentExpr()->HasSideEffects(*ASTContext))
      {
        exprt operand;
        if (get_expr(*unary.getArgumentExpr(), operand))
          return true;

        new_expr = exprt("comma", sizeof_expr.type());
        new_expr.copy_to_operands(address_of_exprt(operand), sizeof_expr);
        break;
      }

      new_expr = std::move(sizeof_expr);
      break;
    }

    // alignof / __alignof / _Alignof / vec_step: clang folds these to a
    // constant; they carry no allocation type, so keep the folded value.
    clang::Expr::EvalResult result;
    if (unary.EvaluateAsInt(result, *ASTContext))
    {
      new_expr = constant_exprt(
        integer2binary(
          result.Val.getInt().getZExtValue(), bv_width(size_type())),
        integer2string(result.Val.getInt().getZExtValue()),
        size_type());
    }
    else
    {
      log_error(
        "Unsupported non-constant UnaryExprOrTypeTrait of kind {}",
        static_cast<int>(unary.getKind()));
      return true;
    }
    break;
  }

  // A function call expr
  // It can be undefined here, the symbol will be added in
  // adjust_expr::adjust_side_effect_function_call
  case clang::Stmt::CallExprClass:
  {
    const clang::CallExpr &function_call =
      static_cast<const clang::CallExpr &>(stmt);

    const clang::Stmt *callee = function_call.getCallee();

#if CLANG_VERSION_MAJOR > 14
    if (
      function_call.isCallToStdMove() ||
      function_call.getBuiltinCallee() == clang::Builtin::BIforward)
    {
      if (get_expr(*function_call.getArg(0), new_expr))
        return true;

      break;
    }
#endif

    exprt callee_expr;
    if (get_expr(*callee, callee_expr))
      return true;

    typet type;
    clang::QualType qtype = function_call.getCallReturnType(*ASTContext);
    // Sema types a custom-typechecked builtin's call itself: on an unsigned
    // char, __sync_fetch_and_add calls the char-returning _1 variant.
    if (
      const unsigned id = function_call.getBuiltinCallee();
      id && ASTContext->BuiltinInfo.hasCustomTypechecking(id))
      qtype = function_call.getType();
    if (get_type(qtype, type))
      return true;

    side_effect_expr_function_callt call;
    call.function() = callee_expr;
    call.type() = type;

    for (const clang::Expr *arg : function_call.arguments())
    {
      exprt single_arg;
      if (get_expr(elided_copy_source(*arg), single_arg))
        return true;

      call.arguments().push_back(single_arg);
    }
    set_neon_compare_zero_lane_type(function_call, call);

    new_expr = std::move(call);
    break;
  }

  case clang::Stmt::MemberExprClass:
  {
    const clang::MemberExpr &member =
      static_cast<const clang::MemberExpr &>(stmt);

    // special treatment for MemberExpr referring to an enumerator
    if (
      const auto *e =
        llvm::dyn_cast<clang::EnumConstantDecl>(member.getMemberDecl()))
    {
      if (get_enum_value(e, new_expr))
        return true;

      break;
    }

    if (get_member_expr(member, new_expr))
      return true;

    break;
  }

  case clang::Stmt::CompoundLiteralExprClass:
  {
    const clang::CompoundLiteralExpr &compound =
      static_cast<const clang::CompoundLiteralExpr &>(stmt);

    exprt initializer;
    if (get_expr(*compound.getInitializer(), initializer))
      return true;

    typet t = initializer.type();

    /* A compound literal is an LValue that has associated static or automatic
     * storage, depending on whether it appears in file or block scope.
     * Therefore, in C, for instance a pointer to it can be taken and used
     * within the same block without restrictions, e.g.
     *
     *   int *p = &(int){0}, x = 42;
     *   memcpy(p, &x, sizeof(int));
     *   assert(*p == 42);
     *
     * It has the same semantics as an non-anonymous variable of the
     * corresponding type. Thus, we introduce a new symbol to represent it.
     */

    /* Give the symbol a recognizable name to show in the counter-example */
    std::string path = location.file().as_string();
    std::string name_prefix =
      path + ":" + location.get_line().as_string() + "$compound-literal$";
    symbolt &cl = anon_symbol.new_symbol(context, t, name_prefix);
    /* .name and .id have already been assigned by new_symbol() above */
    get_default_symbol(
      cl, get_modulename_from_path(path), t, cl.name, cl.id, location);

    cl.static_lifetime =
      compound.isFileScope() || (!current_block && !in_ctor_initializer);
    cl.is_extern = false;
    cl.file_local = true;
    cl.set_value(initializer);

    new_expr = symbol_expr(cl);

    if (!cl.static_lifetime && !current_block)
    {
      /* A mem-initializer: bind to a local of a statement expression, so
       * each constructor call gets its own object (R154 residual). */
      code_declt decl(new_expr);
      decl.copy_to_operands(initializer);
      decl.location() = location;
      code_expressiont value;
      value.op0() = new_expr;
      code_blockt binding;
      binding.move_to_operands(decl, value);
      side_effect_exprt stmt_expr("statement_expression", t);
      stmt_expr.move_to_operands(binding);
      new_expr.swap(stmt_expr);
    }
    else if (!cl.static_lifetime)
    {
      /* The underlying storage is automatic here, i.e., local. In order for
       * it to be recognized as being local in ESBMC, it requires a declaration,
       * see, e.g., goto_programt::get_decl_identifiers(). So we'll add one.
       * It goes before the enclosing statement, which may be a loop or a
       * labelled statement, so the object is initialised where the literal is
       * evaluated, each time it is (C17 6.5.2.5p5). */
      current_block->operands().push_back(code_declt(new_expr));

      side_effect_exprt assign("assign", t);
      assign.copy_to_operands(new_expr, initializer);
      exprt comma("comma", t);
      comma.copy_to_operands(assign, new_expr);
      new_expr = std::move(comma);
    }
    else
    {
      /* Symbols appearing in file scope do not need a declaration.
       * clang_c_main::static_lifetime_init() takes care of the initialization.
       */
    }

    break;
  }

  case clang::Stmt::AddrLabelExprClass:
  {
    const clang::AddrLabelExpr &addrlabelExpr =
      static_cast<const clang::AddrLabelExpr &>(stmt);

    auto it = std::find(
      address_taken_labels.begin(),
      address_taken_labels.end(),
      addrlabelExpr.getLabel());
    if (it == address_taken_labels.end())
    {
      log_error(
        "address taken of label '{}' outside a converted function body",
        addrlabelExpr.getLabel()->getName().str());
      return true;
    }

    typet t;
    if (get_type(addrlabelExpr.getType(), t))
      return true;

    new_expr = typecast_exprt(
      label_address(std::distance(address_taken_labels.begin(), it)), t);
    break;
  }

  case clang::Stmt::StmtExprClass:
  {
    const clang::StmtExpr &stmtExpr =
      static_cast<const clang::StmtExpr &>(stmt);

    typet t;
    if (get_type(stmtExpr.getType(), t))
      return true;

    exprt subStmt;
    if (get_expr(*stmtExpr.getSubStmt(), subStmt))
      return true;

    side_effect_exprt stmt_expr("statement_expression", t);
    stmt_expr.copy_to_operands(subStmt);

    new_expr = std::move(stmt_expr);
    break;
  }

  case clang::Stmt::CXXNullPtrLiteralExprClass:
  case clang::Stmt::GNUNullExprClass:
  {
    const clang::Expr &gnun = static_cast<const clang::Expr &>(stmt);

    typet t;
    if (get_type(gnun.getType(), t))
      return true;

    new_expr = gen_zero(t);
    break;
  }
  // Casts expression:
  // Implicit: float f = 1; equivalent to float f = (float) 1;
  // CStyle: int a = (int) 3.0;
  case clang::Stmt::ImplicitCastExprClass:
  case clang::Stmt::CStyleCastExprClass:
  {
    const clang::CastExpr &cast = static_cast<const clang::CastExpr &>(stmt);

    if (get_cast_expr(cast, new_expr))
      return true;

    break;
  }

  // Binary expression such as a+1, a-1 and assignments
  case clang::Stmt::BinaryOperatorClass:
  case clang::Stmt::CompoundAssignOperatorClass:
  {
    const clang::BinaryOperator &binop =
      static_cast<const clang::BinaryOperator &>(stmt);

    if (get_binary_operator_expr(binop, new_expr))
      return true;

    break;
  }

  // This is the ternary if
  case clang::Stmt::ConditionalOperatorClass:
  {
    const clang::ConditionalOperator &ternary_if =
      static_cast<const clang::ConditionalOperator &>(stmt);

    exprt cond;
    if (get_expr(*ternary_if.getCond(), cond))
      return true;

    exprt then;
    if (get_expr(*ternary_if.getTrueExpr()->IgnoreParens(), then))
      return true;

    exprt else_expr;
    if (get_expr(*ternary_if.getFalseExpr()->IgnoreParens(), else_expr))
      return true;

    typet t;
    if (get_type(ternary_if.getType(), t))
      return true;

    exprt if_expr("if", t);
    if_expr.copy_to_operands(cond, then, else_expr);

    // A branching waypoint for a ternary points at its ?, so locate the
    // expression there: goto_sideeffects copies this location to the IF
    // instruction it lowers the ternary to (#9883).
    clang::PresumedLoc qLoc;
    get_presumed_location(ternary_if.getQuestionLoc(), qLoc);
    if (!qLoc.isInvalid())
    {
      location.set_line(qLoc.getLine());
      location.set_column(qLoc.getColumn());
    }

    new_expr = std::move(if_expr);
    break;
  }

  // This is the gcc's ternary if extension
  case clang::Stmt::BinaryConditionalOperatorClass:
  {
    const clang::BinaryConditionalOperator &ternary_if =
      static_cast<const clang::BinaryConditionalOperator &>(stmt);

    exprt cond;
    if (get_expr(*ternary_if.getCond(), cond))
      return true;

    exprt else_expr;
    if (get_expr(*ternary_if.getFalseExpr(), else_expr))
      return true;

    typet t;
    if (get_type(ternary_if.getType(), t))
      return true;

    side_effect_exprt gcc_ternary("gcc_conditional_expression", t);
    gcc_ternary.copy_to_operands(cond, else_expr);

    new_expr = std::move(gcc_ternary);
    break;
  }

  case clang::Stmt::ConvertVectorExprClass:
  {
    // TODO: Creating a fake call that is a passthrough should be simpler
    const clang::ConvertVectorExpr &convertVector =
      static_cast<const clang::ConvertVectorExpr &>(stmt);

    side_effect_expr_function_callt fake_call;
    code_typet t;
    if (get_type(convertVector.getType(), t.return_type()))
      return true;

    assert(t.return_type().is_vector());
    fake_call.type() = t.return_type();

    exprt e;
    if (get_expr(*convertVector.getSrcExpr(), e))
      return true;

    t.arguments().emplace_back(e.type());
    fake_call.arguments().push_back(e);

    fake_call.function() = symbol_exprt("c:@F@__ESBMC_convertvector", t);
    fake_call.function().name("__ESBMC_convertvector");
    new_expr.swap(fake_call);
    return false;
  }

  // A shufflevector statement
  case clang::Stmt::ShuffleVectorExprClass:
  {
    // TODO: Creating a fake call that is a passthrough should be simpler
    const clang::ShuffleVectorExpr &shuffle =
      static_cast<const clang::ShuffleVectorExpr &>(stmt);

    side_effect_expr_function_callt fake_call;
    code_typet t;
    if (get_type(shuffle.getType(), t.return_type()))
      return true;

    assert(t.return_type().is_vector());
    fake_call.type() = t.return_type();

    for (unsigned j = 0; j < shuffle.getNumSubExprs(); j++)
    {
      exprt e;
      if (get_expr(*shuffle.getExpr(j), e))
        return true;

      t.arguments().emplace_back(e.type());
      fake_call.arguments().push_back(e);
    }

    fake_call.function() = symbol_exprt("c:@F@__ESBMC_shufflevector", t);
    fake_call.function().name("__ESBMC_shufflevector");
    new_expr.swap(fake_call);
    return false;
  }

  // An initialize statement, such as int a[3] = {1, 2, 3}
  case clang::Stmt::InitListExprClass:
  {
    const clang::InitListExpr &init_stmt =
      static_cast<const clang::InitListExpr &>(stmt);

    typet t;
    if (get_type(init_stmt.getType(), t))
      return true;

    exprt inits;

    t = get_complete_type(t, ns);

    // `char a[4] = {"ab"}` initialises the whole array from the literal
    // (C11 6.7.9p14), which clang has already typed as `char[4]`.
    if (init_stmt.isStringLiteralInit())
    {
      if (get_expr(*init_stmt.getInit(0), new_expr))
        return true;
      break;
    }

    // `T x{y}` with y of class type T copy-initialises x from y rather than
    // initialising its first member (CWG 1467, CWG 2137).
    if (
      init_stmt.getType()->isRecordType() && init_stmt.getNumInits() == 1 &&
      ASTContext->hasSameUnqualifiedType(
        init_stmt.getType(), init_stmt.getInit(0)->getType()))
    {
      if (get_expr(*init_stmt.getInit(0), new_expr))
        return true;
      break;
    }

    // Structs/unions/arrays put the initializer on operands
    if (t.is_struct() || t.is_array() || t.is_vector())
    {
      /* Initialize everything to zero;
       * padding is taken care of later in adjust() */
      inits = gen_zero(t);

      // In C++17/20 aggregate-init of a derived struct, Clang places one
      // InitListExpr per base-class sub-object, but ESBMC's IR flattens all
      // base-class components into the struct. Flatten before matching.
      std::vector<exprt> flat_inits;
      if (get_list_inits(init_stmt, flat_inits))
        return true;

      unsigned int num = static_cast<unsigned>(flat_inits.size());
      for (unsigned int i = 0, j = 0; (i < inits.operands().size() && j < num);
           ++i)
      {
        const struct_union_typet::componentt *c = nullptr;
        if (t.is_struct())
        {
          c = &to_struct_union_type(t).components()[i];
          assert(!c->get_is_padding());
          if (c->get_is_unnamed_bitfield())
            continue;
        }

        exprt init = flat_inits[j++];

        typet elem_type;
        if (t.is_struct())
          elem_type = c->type();
        else if (t.is_array())
          elem_type = to_array_type(t).subtype();
        else
          elem_type = to_vector_type(t).subtype();

        // The elements of a flexible array member (see get_flexible_object)
        // would be lost in its type, which has none.
        if (
          t.is_struct() && elem_type.is_array() && init.type().is_array() &&
          to_array_type(elem_type).size().is_zero())
          to_struct_type(inits.type()).components()[i].type() = init.type();
        else
          gen_typecast(ns, init, elem_type);
        inits.operands().at(i) = init;
      }

      // The elements past the list are initialised by the filler
      // ([dcl.init.aggr]/5), which runs a constructor or a default member
      // initializer where the class has one.
      if (t.is_array())
      {
        exprt filler;
        if (get_array_filler(init_stmt, filler))
          return true;
        if (filler.is_not_nil())
        {
          gen_typecast(ns, filler, to_array_type(t).subtype());
          for (std::size_t i = num; i < inits.operands().size(); ++i)
            inits.operands()[i] = filler;
        }
      }
    }
    else if (t.is_union())
    {
      /* The Clang AST either contains a single initializer for union-typed
       * expressions or none for the empty union. Create a constant expression
       * of the right type and set its init-expression, if it exists.
       * The init expression has to be the only operand to this expression
       * regardless of the position the initialized field is being declared. */
      inits = gen_zero(t);
      if (init_stmt.getNumInits() > 0)
      {
        assert(init_stmt.getNumInits() == 1);
        exprt init;
        if (get_list_element(*init_stmt.getInit(0), init))
          return true;
        inits.operands().at(0) = init;

        // set which field is being initialized
        if (const auto *fd = init_stmt.getInitializedFieldInUnion())
        {
          // Name the field as its component is named: an anonymous member
          // has no source name.
          std::string name;
          std::string id;
          get_decl_name(*fd, name, id);
          to_union_expr(inits).set_component_name(id);
          gen_typecast(ns, inits.op0(), to_union_type(t).component_type(id));
        }
      }
    }
    else if (t.id() == typet::t_complex && init_stmt.getNumInits() == 2)
    {
      // Clang extension: `_Complex T z = {re, im}`; excess parts are dropped.
      const typet &elem_type = to_complex_type(t).base_type();
      inits = struct_exprt(t);
      for (unsigned int i = 0; i < 2; ++i)
      {
        exprt part;
        if (get_expr(*init_stmt.getInit(i), part))
          return true;
        gen_typecast(ns, part, elem_type);
        inits.copy_to_operands(part);
      }
    }
    else if (init_stmt.getNumInits() == 0)
    {
      /* We have a list initializer with no elements.
       * So per https://en.cppreference.com/w/cpp/language/list_initialization
       * we perform value-initialization.
       * > Otherwise, if the braced-init-list has no elements, T is
       * value-initialized. And per
       * https://en.cppreference.com/w/cpp/language/value_initialization > The
       * effects of value-initialization are: > ... > - Otherwise, the object is
       * zero-initialized. So we just zero-initialize the object.
       */
      /* The rule is the type's, not the scalar types' alone, but gen_zero
       * answers nil for a type it cannot build a value of (an incomplete
       * struct, as `std::hash<std::thread::id>` stays in #7643). */
      inits = gen_zero(t);
      if (inits.is_nil())
        return report_unsupported_init_list(init_stmt);
    }
    else if (init_stmt.getNumInits() == 1)
    {
      if (get_expr(*init_stmt.getInit(0), inits))
        return true;
    }
    else
      return report_unsupported_init_list(init_stmt);

    new_expr = std::move(inits);
    break;
  }

  case clang::Stmt::ImplicitValueInitExprClass:
  {
    const clang::ImplicitValueInitExpr &init_stmt =
      static_cast<const clang::ImplicitValueInitExpr &>(stmt);

    typet t;
    if (get_type(init_stmt.getType(), t))
      return true;

    new_expr = gen_zero(get_complete_type(t, ns));
    break;
  }

  // C++20 parenthesised aggregate initialisation: S s(1, 2). Per
  // [dcl.init.general] in N4861, the args bind positionally to non-static
  // data members in declaration order, with base sub-objects flattened
  // into the same flat sequence the way they are for InitListExpr.
  case clang::Stmt::CXXParenListInitExprClass:
  {
    const clang::CXXParenListInitExpr &init_stmt =
      static_cast<const clang::CXXParenListInitExpr &>(stmt);

    typet t;
    if (get_type(init_stmt.getType(), t))
      return true;

    t = get_complete_type(t, ns);
    auto args = init_stmt.getInitExprs();
    exprt inits;

    if (t.is_struct() || t.is_array() || t.is_vector())
    {
      inits = gen_zero(t);

      // Mirror InitListExpr: when the target has base sub-objects, replace
      // any arg whose type is a direct base with its flattened scalar
      // fields so the positional mapping lines up with ESBMC's flattened
      // struct components.
      std::vector<exprt> flat_inits;
      const auto *cxxrd = init_stmt.getType()->getAsCXXRecordDecl();

      // Under the nested base-subobject layout the target carries one
      // "@base@<id>" component per direct base, so a base-typed argument maps
      // to a single element and must NOT be expanded into the base's fields
      // (which is what the legacy flattened layout required). See #1866, #3894.
      bool nested_layout = false;
      if (t.is_struct())
        for (const auto &c : to_struct_type(t).components())
          if (c.get_bool("is_base_subobject"))
          {
            nested_layout = true;
            break;
          }

      const bool has_bases =
        cxxrd && cxxrd->getNumBases() > 0 && !nested_layout;
      for (const clang::Expr *e : args)
      {
        if (has_bases)
        {
          const clang::Type *etype =
            e->getType().getCanonicalType().getTypePtr();
          bool is_base = llvm::any_of(
            cxxrd->bases(), [&](const clang::CXXBaseSpecifier &base) {
              return base.getType().getCanonicalType().getTypePtr() == etype;
            });
          if (is_base)
          {
            exprt base_expr;
            if (get_expr(*e, base_expr))
              return true;
            for (const auto &field :
                 to_struct_type(ns.follow(base_expr.type())).components())
              if (!field.get_is_unnamed_bitfield())
                flat_inits.push_back(
                  member_exprt(base_expr, field.name(), field.type()));
            continue;
          }
        }
        exprt val;
        if (get_expr(*e, val))
          return true;
        flat_inits.push_back(std::move(val));
      }

      const unsigned num = static_cast<unsigned>(flat_inits.size());
      for (unsigned i = 0, j = 0; i < inits.operands().size() && j < num; ++i)
      {
        const struct_union_typet::componentt *c = nullptr;
        if (t.is_struct())
        {
          c = &to_struct_union_type(t).components()[i];
          assert(!c->get_is_padding());
          if (c->get_is_unnamed_bitfield())
            continue;
        }

        exprt init = flat_inits[j++];

        typet elem_type;
        if (t.is_struct())
          elem_type = c->type();
        else if (t.is_array())
          elem_type = to_array_type(t).subtype();
        else
          elem_type = to_vector_type(t).subtype();

        gen_typecast(ns, init, elem_type);
        // Unlike a braced list, this does not extend the lifetime of a
        // temporary bound to a reference member ([class.temporary]/6);
        // the cast keeps goto_convert from treating it as extended.
        if (
          init.id() == "address_of" && is_lvalue_or_rvalue_reference(elem_type))
          init = typecast_exprt(init, elem_type);
        inits.operands().at(i) = init;
      }
    }
    else if (t.is_union())
    {
      inits = gen_zero(t);
      if (!args.empty())
      {
        assert(args.size() == 1);
        exprt init;
        if (get_expr(*args[0], init))
          return true;
        inits.operands().at(0) = init;
        if (const auto *fd = init_stmt.getInitializedFieldInUnion())
        {
          std::string name;
          std::string id;
          get_decl_name(*fd, name, id);
          to_union_expr(inits).set_component_name(id);
          gen_typecast(ns, inits.op0(), to_union_type(t).component_type(id));
        }
      }
    }
    else if (args.empty())
    {
      inits = gen_zero(t);
    }
    else
    {
      assert(args.size() == 1);
      if (get_expr(*args[0], inits))
        return true;
    }

    new_expr = std::move(inits);
    break;
  }

  case clang::Stmt::GenericSelectionExprClass:
  {
    const clang::GenericSelectionExpr &gen =
      static_cast<const clang::GenericSelectionExpr &>(stmt);

    if (get_expr(*gen.getResultExpr(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::VAArgExprClass:
  {
    const clang::VAArgExpr &vaa = static_cast<const clang::VAArgExpr &>(stmt);

    exprt expr;
    if (get_expr(*vaa.getSubExpr(), expr))
      return true;

    typet t;
    if (get_type(vaa.getType(), t))
      return true;

    exprt vaa_expr("builtin_va_arg", t);
    vaa_expr.copy_to_operands(expr);

    new_expr = std::move(vaa_expr);
    break;
  }

  case clang::Stmt::ConstantExprClass:
  {
    const clang::ConstantExpr &c =
      static_cast<const clang::ConstantExpr &>(stmt);

    if (c.hasAPValueResult())
    {
      clang::APValue value = c.getAPValueResult();
      clang::QualType ct = c.getType();
      if (!get_APValue_expr(value, new_expr, &ct))
        break;
    }

    if (get_expr(*c.getSubExpr(), new_expr))
      return true;

    break;
  }

  /*
    The following enum values are the basic elements of a program,
    defined on the Stmt class
  */

  // Declaration of variables, it is created as a decl-block to
  // allow declarations like int a,b;
  case clang::Stmt::DeclStmtClass:
  {
    const clang::DeclStmt &decl = static_cast<const clang::DeclStmt &>(stmt);

    const auto &declgroup = decl.getDeclGroup();

    codet decls("decl-block");
    for (auto *it : declgroup)
    {
      exprt single_decl;
      if (snapshot_vla_sizes(*it, decls) || get_decl(*it, single_decl))
        return true;

      decls.operands().push_back(single_decl);
    }

    new_expr = std::move(decls);
    break;
  }

  // A compound statement is a scope/block
  case clang::Stmt::CompoundStmtClass:
  {
    const clang::CompoundStmt &compound_stmt =
      static_cast<const clang::CompoundStmt &>(stmt);

    code_blockt block;
    code_blockt *old_block = current_block;
    current_block = &block;
    for (auto const &stmt : compound_stmt.body())
    {
      exprt statement;
      if (get_expr(*stmt, statement))
        return true;

      convert_expression_to_code(statement);
      block.operands().push_back(statement);
    }

    // Set the end location for blocks
    locationt location_end;
    get_final_location_from_stmt(stmt, location_end);

    block.end_location(location_end);

    new_expr = std::move(block);
    current_block = old_block;
    break;
  }

  // A case statement inside a switch. The detail here is that we
  // construct it as a label
  case clang::Stmt::CaseStmtClass:
  {
    const clang::CaseStmt &case_stmt =
      static_cast<const clang::CaseStmt &>(stmt);

    exprt value;
    exprt range_hi = nil_exprt();
    if (
      get_expr(*case_stmt.getLHS(), value) ||
      (case_stmt.caseStmtIsGNURange() &&
       get_expr(*case_stmt.getRHS(), range_hi)))
      return true;

    exprt sub_stmt;
    if (get_expr(*case_stmt.getSubStmt(), sub_stmt))
      return true;

    code_switch_caset switch_case;
    switch_case.case_op() = std::move(value);
    if (range_hi.is_not_nil())
      switch_case.case_range_hi() = std::move(range_hi);

    convert_expression_to_code(sub_stmt);
    switch_case.code() = to_code(sub_stmt);

    new_expr = std::move(switch_case);
    break;
  }

  // A default statement inside a switch. Same as before, we construct
  // as a label, the difference is that we set default to true
  case clang::Stmt::DefaultStmtClass:
  {
    const clang::DefaultStmt &default_stmt =
      static_cast<const clang::DefaultStmt &>(stmt);

    exprt sub_stmt;
    if (get_expr(*default_stmt.getSubStmt(), sub_stmt))
      return true;

    code_switch_caset switch_case;
    switch_case.set_default(true);

    convert_expression_to_code(sub_stmt);
    switch_case.code() = to_code(sub_stmt);

    new_expr = std::move(switch_case);
    break;
  }

  // A label on the program
  case clang::Stmt::LabelStmtClass:
  {
    const clang::LabelStmt &label_stmt =
      static_cast<const clang::LabelStmt &>(stmt);

    exprt sub_stmt;
    if (get_expr(*label_stmt.getSubStmt(), sub_stmt))
      return true;

    convert_expression_to_code(sub_stmt);

    code_labelt label;
    label.set_label(label_stmt.getName());
    label.code() = to_code(sub_stmt);

    new_expr = std::move(label);
    break;
  }

  // An if then else statement. The else statement may not
  // exist, so we must check before constructing its exprt.
  // We always to try to cast its condition to bool
  case clang::Stmt::IfStmtClass:
  {
    const clang::IfStmt &ifstmt = static_cast<const clang::IfStmt &>(stmt);

    // C++23 `if consteval` / `if !consteval` carries no condition in the AST.
    // At runtime the consteval branch is never taken, so lower to the
    // runtime-active branch only (or skip entirely).
    if (ifstmt.isConsteval())
    {
      const clang::Stmt *runtime_branch =
        ifstmt.isNegatedConsteval() ? ifstmt.getThen() : ifstmt.getElse();

      if (runtime_branch != nullptr)
      {
        if (get_expr(*runtime_branch, new_expr))
          return true;
        convert_expression_to_code(new_expr);
      }
      else
        new_expr = code_skipt();
      break;
    }

    // A condition that declares a variable keeps the declaration in
    // getConditionVariableDeclStmt() and the contextual conversion to bool in
    // getCond(). Taking the declaration as the condition drops the
    // conversion, handing the backend a class-typed condition (issue #4078).
    exprt cond;
    if (get_expr(*ifstmt.getCond(), cond))
      return true;

    exprt then;
    if (get_scoped_body(*ifstmt.getThen(), then))
      return true;

    convert_expression_to_code(then);

    codet if_expr("ifthenelse");
    if_expr.copy_to_operands(cond, then);

    const clang::Stmt *else_stmt = ifstmt.getElse();

    if (else_stmt)
    {
      exprt else_expr;
      if (get_scoped_body(*else_stmt, else_expr))
        return true;

      convert_expression_to_code(else_expr);
      if_expr.copy_to_operands(else_expr);
    }

    // C++17 init-statement: `if (init; cond)`, and a condition that declares
    // a variable: `if (T v = e)`. Both put statements before the branch, so
    // wrap them and the resulting if in a block; the init runs first.
    code_blockt block;
    bool needs_block = false;

    if (const clang::Stmt *init_stmt = ifstmt.getInit())
    {
      exprt init;
      if (get_expr(*init_stmt, init))
        return true;
      convert_expression_to_code(init);
      block.move_to_operands(init);
      needs_block = true;
    }

    if (const clang::Stmt *cond_decl = ifstmt.getConditionVariableDeclStmt())
    {
      exprt decl;
      if (get_expr(*cond_decl, decl))
        return true;
      convert_expression_to_code(decl);
      block.move_to_operands(decl);
      needs_block = true;
    }

    if (needs_block)
    {
      block.copy_to_operands(if_expr);
      new_expr = std::move(block);
    }
    else
      new_expr = std::move(if_expr);
    break;
  }

  // A switch statement.
  case clang::Stmt::SwitchStmtClass:
  {
    const clang::SwitchStmt &switch_stmt =
      static_cast<const clang::SwitchStmt &>(stmt);

    const clang::Stmt *cond_expr = switch_stmt.getConditionVariableDeclStmt();
    if (cond_expr == nullptr)
      cond_expr = switch_stmt.getCond();

    exprt cond;
    if (get_expr(*cond_expr, cond))
      return true;

    codet body;
    if (get_expr(*switch_stmt.getBody(), body))
      return true;

    code_switcht switch_code;
    switch_code.value() = std::move(cond);
    switch_code.body() = std::move(body);

    // C++17 init-statement: `switch (init; cond)`. Wrap as for IfStmt.
    if (const clang::Stmt *init_stmt = switch_stmt.getInit())
    {
      exprt init;
      if (get_expr(*init_stmt, init))
        return true;
      convert_expression_to_code(init);

      code_blockt block;
      block.move_to_operands(init);
      block.copy_to_operands(switch_code);
      new_expr = std::move(block);
    }
    else
      new_expr = std::move(switch_code);
    break;
  }

  // A while statement. Even if its body is empty, an CompoundStmt
  // is generated for it. We always try to cast its condition to bool
  case clang::Stmt::WhileStmtClass:
  {
    const clang::WhileStmt &while_stmt =
      static_cast<const clang::WhileStmt &>(stmt);

    exprt cond;
    if (get_expr(*while_stmt.getCond(), cond))
      return true;

    codet body = code_skipt();
    if (get_scoped_body(*while_stmt.getBody(), body))
      return true;

    convert_expression_to_code(body);

    code_whilet code_while;

    // `while (T v = e)` declares v afresh on every iteration and tests its
    // conversion to bool, so the declaration belongs at the top of the body
    // -- which is also where continue lands -- rather than in the condition,
    // where it would displace the conversion (issue #4078).
    if (
      const clang::Stmt *cond_decl = while_stmt.getConditionVariableDeclStmt())
    {
      exprt decl;
      if (get_expr(*cond_decl, decl))
        return true;
      convert_expression_to_code(decl);

      code_ifthenelset leave;
      leave.cond() = gen_not(cond);
      leave.then_case() = code_breakt();

      code_blockt guarded;
      guarded.move_to_operands(decl);
      guarded.copy_to_operands(leave);
      guarded.copy_to_operands(body);

      code_while.cond() = true_exprt();
      code_while.body() = std::move(guarded);
    }
    else
    {
      code_while.cond() = std::move(cond);
      code_while.body() = std::move(body);
    }

    new_expr = std::move(code_while);
    break;
  }

  // A dowhile statement. Even if its body is empty, an CompoundStmt
  // is generated for it. We always try to cast its condition to bool
  case clang::Stmt::DoStmtClass:
  {
    const clang::DoStmt &do_stmt = static_cast<const clang::DoStmt &>(stmt);

    exprt cond;
    if (get_expr(*do_stmt.getCond(), cond))
      return true;

    codet body = code_skipt();
    if (get_scoped_body(*do_stmt.getBody(), body))
      return true;

    convert_expression_to_code(body);

    code_dowhilet code_while;
    code_while.cond() = std::move(cond);
    code_while.body() = std::move(body);

    new_expr = std::move(code_while);
    break;
  }

  // A For statement. Even if its body is empty, an CompoundStmt
  // is generated for it. We always try to cast its condition to bool.
  // Its parameters might be empty, so we have to check them all before
  // converting
  case clang::Stmt::ForStmtClass:
  {
    const clang::ForStmt &for_stmt = static_cast<const clang::ForStmt &>(stmt);

    codet init = code_skipt();
    const clang::Stmt *init_stmt = for_stmt.getInit();
    if (init_stmt && get_expr(*init_stmt, init))
      return true;

    convert_expression_to_code(init);

    exprt cond = true_exprt();
    if (const clang::Stmt *c = for_stmt.getCond(); c && get_expr(*c, cond))
      return true;

    codet inc = code_skipt();
    const clang::Stmt *inc_stmt = for_stmt.getInc();
    if (inc_stmt)
      get_expr(*inc_stmt, inc);

    convert_expression_to_code(inc);

    codet body = code_skipt();
    const clang::Stmt *body_stmt = for_stmt.getBody();
    if (body_stmt && get_scoped_body(*body_stmt, body))
      return true;

    convert_expression_to_code(body);

    code_fort code_for;
    code_for.init() = std::move(init);
    code_for.cond() = cond;
    code_for.iter() = std::move(inc);
    code_for.body() = body;

    // `for (a; T v = e; b)` re-declares v each iteration. Moving the
    // declaration and the test into the body keeps the loop a code_fort, so
    // continue still reaches the increment (goto_convertt::convert_for sets
    // the continue target there) while v is rebuilt on every pass -- putting
    // the declaration in the condition would drop its conversion to bool,
    // and putting it in the init would evaluate it once (issue #4078).
    if (const clang::Stmt *cond_decl = for_stmt.getConditionVariableDeclStmt())
    {
      exprt decl;
      if (get_expr(*cond_decl, decl))
        return true;
      convert_expression_to_code(decl);

      code_ifthenelset leave;
      leave.cond() = gen_not(cond);
      leave.then_case() = code_breakt();

      code_blockt guarded;
      guarded.move_to_operands(decl);
      guarded.copy_to_operands(leave);
      guarded.copy_to_operands(body);

      code_for.cond() = true_exprt();
      code_for.body() = std::move(guarded);
    }

    new_expr = std::move(code_for);
    break;
  }

  // a goto instruction to a label
  case clang::Stmt::GotoStmtClass:
  {
    const clang::GotoStmt &goto_stmt =
      static_cast<const clang::GotoStmt &>(stmt);

    code_gotot code_goto;
    code_goto.set_destination(goto_stmt.getLabel()->getName().str());

    new_expr = std::move(code_goto);
    break;
  }

  case clang::Stmt::IndirectGotoStmtClass:
  {
    const clang::IndirectGotoStmt &goto_stmt =
      static_cast<const clang::IndirectGotoStmt &>(stmt);

    // clang was able to compute the target, so this became a
    // common goto
    if (goto_stmt.getConstantTarget())
    {
      code_gotot code_goto;
      code_goto.set_destination(goto_stmt.getConstantTarget()->getName().str());

      new_expr = std::move(code_goto);
    }
    else
    {
      exprt target;
      if (get_expr(*goto_stmt.getTarget(), target))
        return true;

      // Dispatch over every address-taken label. A label address is the only
      // value the target can legally hold, so the chain is exhaustive; the
      // trailing assertion catches the programs where it is not.
      code_blockt dispatch;
      for (std::size_t i = 0; i < address_taken_labels.size(); ++i)
      {
        code_ifthenelset branch;
        branch.cond() = equality_exprt(
          target, typecast_exprt(label_address(i), target.type()));
        branch.then_case() =
          code_gotot(address_taken_labels[i]->getName().str());
        dispatch.copy_to_operands(branch);
      }

      code_assertt unreached{false_exprt()};
      get_start_location_from_stmt(stmt, unreached.location());
      unreached.location().comment("invalid computed goto target");
      dispatch.copy_to_operands(unreached);

      new_expr = std::move(dispatch);
    }

    break;
  }

  // A continue statement
  case clang::Stmt::ContinueStmtClass:
    new_expr = code_continuet();
    break;

  // A break statement
  case clang::Stmt::BreakStmtClass:
    new_expr = code_breakt();
    break;

  // A return statement
  case clang::Stmt::ReturnStmtClass:
  {
    const clang::ReturnStmt &ret = static_cast<const clang::ReturnStmt &>(stmt);

    if (!current_functionDecl)
    {
      std::ostringstream oss;
      llvm::raw_os_ostream ross(oss);
      enable_ast_dump_colors(ross, *ASTContext);
      ross << "ESBMC could not find the parent scope for "
           << "the following return statement:"
           << "\n";
      ret.dump(ross, *ASTContext);
      ross.flush();
      log_error("{}", oss.str());
      return true;
    }

    typet return_type;
    if (get_type(current_functionDecl->getReturnType(), return_type))
      return true;

    code_returnt ret_expr;
    if (ret.getRetValue())
    {
      const clang::Expr &retval = *ret.getRetValue();

      exprt val;
      if (get_expr(elided_copy_source(retval), val))
        return true;

      gen_typecast(ns, val, return_type);
      ret_expr.return_value() = std::move(val);
    }

    new_expr = std::move(ret_expr);
    break;
  }

  // Atomic instructions
  case clang::Stmt::AtomicExprClass:
  {
    const clang::AtomicExpr &atm = static_cast<const clang::AtomicExpr &>(stmt);

    if (get_atomic_expr(atm, new_expr))
      return true;

    break;
  }

  case clang::Stmt::SourceLocExprClass:
  {
    /* From Clang docs: Represents a function call to one of __builtin_LINE(),
     * __builtin_COLUMN(), __builtin_FUNCTION(), __builtin_FUNCSIG(),
     * __builtin_FILE(), __builtin_FILE_NAME() or __builtin_source_location().
     */

    const clang::SourceLocExpr &loc =
      static_cast<const clang::SourceLocExpr &>(stmt);
    clang::APValue value = loc.EvaluateInContext(*ASTContext, nullptr);

    /* An APValue represents some constant. For constants derived from source
     * locations, it could either be a string (file / function name) or an int
     * (line / column number). */

    if (get_APValue_expr(value, new_expr))
      return true;

    break;
  }

  // A NULL statement, we ignore it. An example is a lost semicolon on
  // the program
  case clang::Stmt::NullStmtClass:
    new_expr = code_skipt();
    break;

  // GCC assembly instruction: only its operands are modeled
  case clang::Stmt::GCCAsmStmtClass:
  {
    const auto &asm_stmt = static_cast<const clang::GCCAsmStmt &>(stmt);
    config.ansi_c.has_hidden_writes = true;
    if (get_gcc_asm_stmt(asm_stmt, new_expr))
      return true;
    break;
  }

  // MS assembly instruction. We ignore it
  case clang::Stmt::MSAsmStmtClass:
    config.ansi_c.has_hidden_writes = true;
    new_expr = code_skipt();
    break;

  /* According to Clang docs:
   *
   * A type trait used in the implementation of various C++11 and Library TR1
   * trait templates.
   *   __is_pod(int) == true
   *   __is_enum(std::string) == false
   *   __is_trivially_constructible(vector<int>, int*, int*)
   *
   * But it is also used for __builtin_types_compatible_p(ty1, ty2). */
  case clang::Stmt::TypeTraitExprClass:
  {
    const clang::TypeTraitExpr &tte =
      static_cast<const clang::TypeTraitExpr &>(stmt);

    if (tte.isValueDependent())
    {
      std::ostringstream oss;
      llvm::raw_os_ostream ross(oss);
      enable_ast_dump_colors(ross, *ASTContext);
      ross << "Conversion of unsupported value-dependent type-trait expr: \"";
      ross << stmt.getStmtClassName() << "\" to expression"
           << "\n";
      stmt.dump(ross, *ASTContext);
      ross.flush();
      log_error("{}", oss.str());
      return true;
    }

    typet type;
    if (get_type(tte.getType(), type))
      return true;

    assert(
      type.id() == typet::t_bool || type.id() == typet::t_signedbv ||
      type.id() == typet::t_unsignedbv);

    bool value;
#if CLANG_VERSION_MAJOR >= 21
    value = tte.getBoolValue();
#else
    value = tte.getValue();
#endif
    if (value)
      new_expr = true_exprt();
    else
      new_expr = false_exprt();

    break;
  }

  /* Clang docs:
   *
   * GNU builtin-in function __builtin_choose_expr.
   *
   * This AST node is similar to the conditional operator (?:) in C, with the
   * following exceptions:
   *
   * - the test expression must be a integer constant expression.
   * - the expression returned acts like the chosen subexpression in every
   *   visible way: the type is the same as that of the chosen subexpression,
   *   and all predicates (whether it's an l-value, whether it's an integer
   *   constant expression, etc.) return the same result as for the chosen
   *   sub-expression.
   */
  case clang::Stmt::ChooseExprClass:
  {
    const clang::ChooseExpr &cexpr =
      static_cast<const clang::ChooseExpr &>(stmt);

    if (get_expr(*cexpr.getChosenSubExpr(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::AttributedStmtClass:
  {
    const clang::AttributedStmt &astmt =
      static_cast<const clang::AttributedStmt &>(stmt);

    // First, convert the sub-statement
    if (get_expr(*astmt.getSubStmt(), new_expr))
      return true;

    // Check for loop unroll attributes
    for (const auto *attr : astmt.getAttrs())
    {
      if (
        const auto *lha = llvm::dyn_cast<clang::LoopHintAttr>(attr);
        lha && (lha->getOption() == clang::LoopHintAttr::Unroll ||
                lha->getOption() == clang::LoopHintAttr::UnrollCount))

      {
        unsigned unroll_count = 0;

        auto state = lha->getState();
        if (
          state == clang::LoopHintAttr::Full ||
          state == clang::LoopHintAttr::Enable)
        {
          // Full unroll - use sentinel to indicate "no limit"
          unroll_count = UINT_MAX;
        }
        else if (state == clang::LoopHintAttr::Numeric)
        {
          if (clang::Expr *val = lha->getValue())
          {
            if (const auto *lit = llvm::dyn_cast<clang::IntegerLiteral>(val))
              unroll_count = lit->getValue().getZExtValue();
            else
            {
              clang::Expr::EvalResult result;
              if (val->EvaluateAsInt(result, *ASTContext))
                unroll_count = result.Val.getInt().getZExtValue();
            }
          }
        }

        if (unroll_count > 0)
          new_expr.set(
            "#pragma_unroll", irep_idt(std::to_string(unroll_count)));
      }
    }
    break;
  }

  case clang::Stmt::ExprWithCleanupsClass:
  {
    const clang::ExprWithCleanups &ewc =
      static_cast<const clang::ExprWithCleanups &>(stmt);

    if (get_expr(*ewc.getSubExpr(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::MaterializeTemporaryExprClass:
  {
    const clang::MaterializeTemporaryExpr &mtemp =
      static_cast<const clang::MaterializeTemporaryExpr &>(stmt);

    // In newer Clang, the C frontend introduces this node,
    // and it is not certain that it is necessary to create a
    // temporary object as it is in C++ frontend, need more TCs
    if (get_expr(*mtemp.getSubExpr(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::BuiltinBitCastExprClass:
  {
    const clang::BuiltinBitCastExpr &cast =
      static_cast<const clang::BuiltinBitCastExpr &>(stmt);

    typet t;
    if (get_type(cast.getType(), t))
      return true;

    // C++ materialises a prvalue operand, which converts to a reference to
    // the temporary; the bits to reinterpret are the prvalue's.
    const clang::Expr *src = cast.getSubExpr();
    if (const auto *mt = llvm::dyn_cast<clang::MaterializeTemporaryExpr>(src))
      src = mt->getSubExpr();

    if (get_expr(*src, new_expr))
      return true;

    // A call returning T& or T&& converts to a pointer flagged as a
    // reference; the bits to reinterpret are those of the referenced object.
    if (is_lvalue_or_rvalue_reference(new_expr.type()))
      new_expr = dereference_exprt(new_expr, new_expr.type());

    // __builtin_bit_cast / std::bit_cast must reinterpret the value's
    // byte-level representation, NOT perform an arithmetic conversion.  Using
    // gen_typecast here would, e.g., turn
    // `bit_cast<float>(uint32_t{0xFFFFFFFF})` into the float value 4.29e9
    // rather than the IEEE-NaN whose bits match the input.  Use the irep1
    // "bitcast" node, which migrates to bitcast2tc and is handled by symex as a
    // byte-level reinterpret.  See #4191.
    make_bitcast(new_expr, t);
    break;
  }

  default:
  {
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    ross << "Conversion of unsupported clang expr: \"";
    ross << stmt.getStmtClassName() << "\" to expression"
         << "\n";
    stmt.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }
  }

  new_expr.location() = std::move(location);
  return false;
}

bool clang_c_convertert::get_enum_value(
  const clang::EnumConstantDecl *e,
  exprt &new_expr)
{
  assert(e);

  if (!e->getInitExpr())
    return get_APValue_expr(clang::APValue(e->getInitVal()), new_expr);

  if (get_expr(*e->getInitExpr(), new_expr))
    return true;

  return false;
}

#if CLANG_VERSION_MAJOR >= 12
/// A C++20 class-type template argument names a template parameter object: a
/// static const object holding the argument's value ([temp.param]/8). Clang
/// has no declaration for it to convert, so add its symbol on first use.
bool clang_c_convertert::add_template_param_object(
  const clang::TemplateParamObjectDecl &tpo,
  const std::string &name,
  const std::string &id)
{
  typet type;
  if (get_type(tpo.getType(), type))
    return true;
  const clang::QualType qt = tpo.getType();
  exprt value;
  if (get_APValue_expr(tpo.getValue(), value, &qt))
    return true;

  symbolt symbol;
  get_default_symbol(symbol, "", type, name, id, locationt());
  symbol.lvalue = true;
  symbol.static_lifetime = true;
  symbol.set_value(value);
  context.move_symbol_to_context(symbol);
  return false;
}
#endif

bool clang_c_convertert::get_decl_ref(const clang::Decl &d, exprt &new_expr)
{
  // Special case for Enums, we return the constant instead of a reference
  // to the name
  if (const auto *e = llvm::dyn_cast<clang::EnumConstantDecl>(&d))
  {
    if (get_enum_value(e, new_expr))
      return true;

    return false;
  }

  if (const auto *nd = llvm::dyn_cast<clang::ValueDecl>(&d))
  {
    // Everything else should be a value decl
    std::string name;
    std::string id;
    get_decl_name(*nd, name, id);
    rewrite_builtin_ref(d, name, id);

    typet type;

    // Special handling for __ESBMC_return_value: use function return type if
    // available This allows __ESBMC_return_value to have a semi-dynamic type
    // matching the function
    if (name == "__ESBMC_return_value" && current_functionDecl)
    {
      // Use the current function's return type instead of the declared type
      if (get_type(current_functionDecl->getReturnType(), type))
        return true;
    }
    else
    {
      // Normal case: use the declared type
      if (get_type(nd->getType(), type))
        return true;
    }

#if CLANG_VERSION_MAJOR >= 12
    if (
      const auto *tpo = llvm::dyn_cast<clang::TemplateParamObjectDecl>(nd);
      tpo &&
      (!context.find_symbol(id) && add_template_param_object(*tpo, name, id)))
      return true;
#endif

    if (const auto *vd = llvm::dyn_cast<clang::VarDecl>(nd))
    {
      exprt object;
      if (get_flexible_object(*vd, object))
        return true;
      if (object.is_not_nil())
      {
        // Only a member access names the larger type (see get_member_expr).
        new_expr = dereference_exprt(
          typecast_exprt(address_of_exprt(object), pointer_typet(type)), type);
        return false;
      }
    }

    new_expr = exprt("symbol", type);
    new_expr.identifier(id);
    new_expr.name(name);
    return false;
  }

  std::ostringstream oss;
  llvm::raw_os_ostream ross(oss);
  enable_ast_dump_colors(ross, *ASTContext);
  ross << "Conversion of unsupported clang decl ref: \"";
  ross << d.getDeclKindName() << "\" to expression"
       << "\n";
  d.dump(ross);
  ross.flush();
  log_error("{}", oss.str());
  return true;
}

/// `__builtin_copysign`, `__builtin_strchr` and the other `__builtin_`
/// spellings of a <math.h> or <string.h> function have no body; the plain
/// name has an operational model. Those that clang_c_adjust lowers by their
/// own spelling keep it.
bool clang_c_convertert::is_unlowered_libc_builtin(
  const std::string &name) const
{
  // The forms for _FORTIFY_SOURCE, which string.c models as __memcpy_chk etc.
  static const llvm::Regex fortified(
    "^__builtin___(mem(cpy|move|set)|strn?(cpy|cat)|stpcpy)_chk$");
  if (fortified.match(name))
    return true;

  llvm::StringRef lib_name(name);
  if (
    is_name_matched_builtin(name) || compare_unscore_builtin(name, "nan") ||
    !lib_name.consume_front("__builtin_"))
    return false;

  unsigned lib_id = ASTContext->Idents.get(lib_name).getBuiltinID();
  if (!lib_id)
    return false;
  llvm::StringRef header(ASTContext->BuiltinInfo.getHeaderName(lib_id));
  return header == "math.h" || header == "string.h";
}

void clang_c_convertert::rewrite_builtin_ref(
  const clang::Decl &d,
  std::string &name,
  std::string &id) const
{
  static const std::list<std::string> builtins_to_rewrite = {
    "__builtin_malloc",
    "__builtin_calloc",
    "__builtin_memcpy",
    "__builtin_memmove",
    "__builtin_memset",
    "__builtin_memcmp",
    "__builtin_strcpy",
    "__builtin_strncpy",
    "__builtin_strcmp",
    "__builtin_free",
    "__builtin_strlen",
  };
  if (const auto *fd = llvm::dyn_cast<clang::FunctionDecl>(&d))
  {
    unsigned builtin_id = fd->getBuiltinID();
    // A libc that defines `strchr` by calling `__builtin_strchr` must keep
    // calling the builtin, or the rewrite turns the call into recursion.
    llvm::StringRef plain = llvm::StringRef(name).drop_front(
      llvm::StringRef(name).starts_with("__builtin_") ? 10 : 0);
    bool in_own_definition = current_functionDecl &&
                             current_functionDecl->getIdentifier() &&
                             current_functionDecl->getName() == plain;
    if (
      builtin_id && !in_own_definition &&
      ASTContext->BuiltinInfo.isLibFunction(builtin_id) &&
      (std::find(
         builtins_to_rewrite.begin(), builtins_to_rewrite.end(), name) !=
         builtins_to_rewrite.end() ||
       is_unlowered_libc_builtin(name)))
    {
      boost::replace_all(name, "__builtin_", "");
      boost::replace_all(id, "__builtin_", "");
    }
    // arm_neon.h's contiguous and interleaved loads and stores, lane gets and
    // sets, min/max, bitwise selects, widening moves, shifts and multiplies,
    // shifts by an immediate, narrowing moves, reductions across the lanes,
    // absolute values, saturating arithmetic, compares against zero, bit tests,
    // pairwise sums, conversions, rounding, table lookups and extracts,
    // modelled in the C library's neon.c.
    static const llvm::Regex neon_modelled(
      "^__builtin_neon_v((ld|st)(1q?(_x[234])?|[234]q?)_v|"
      "(get|set)q?_lane_(i8|i16|i32|i64|f32|f64)|(max|min|bsl|ext)q?_v|"
      "mull_v|movl_v|shll_n_v|sh[lr]q?_n_v|q?movn_v|qmovun_v|q?r?shru?n_n_v|"
      "(add|max|min)vq?_([su](8|16|32|64)|f32|f64)|addlvq?_[su](8|16|32)|"
      "(q?abs|abd|q(add|sub)|c(eq|gt|lt)z|tst)q?_v|"
      "p(add(q|lq?)?|adalq?)_v|paddd_([su]64|f64)|"
      "cvt[amnp]?q?_([su](32|64)|f32|f64)_v|rnd[amnpix]?q?_v|"
      "tbl[1-4]_v|qtb[lx][1-4]q?_v|fmaq?_v|ca[gl][te]q?_v|qr?dmulhq?_v|"
      "ld1q?_dup_v|(zip|uzp|trn)q?_v|cvtq?_n_([su](32|64)|f32|f64)_v|"
      "cvt_(f32_f64|f64_f32|f16_f32|f32_f16))$");
    if (builtin_id && neon_modelled.match(name))
    {
      boost::replace_all(name, "__builtin_neon_", "__ESBMC_neon_");
      boost::replace_all(id, "__builtin_neon_", "__ESBMC_neon_");
    }
    // adcintrin.h's and adxintrin.h's carry arithmetic, modelled in the C
    // library's x86.c.
    static const llvm::Regex ia32_modelled(
      "^__builtin_ia32_(addcarryx|subborrow)_u(32|64)$");
    if (builtin_id && ia32_modelled.match(name))
    {
      boost::replace_all(name, "__builtin_ia32_", "__ESBMC_ia32_");
      boost::replace_all(id, "__builtin_ia32_", "__ESBMC_ia32_");
    }
  }
}

void clang_c_convertert::convert_derived_to_base(
  exprt &expr,
  const typet &type,
  const clang::CXXRecordDecl *derived,
  const clang::CXXBaseSpecifier *const *path_begin,
  const clang::CXXBaseSpecifier *const *path_end,
  bool checked,
  bool operand_is_pure,
  bool operand_is_prvalue)
{
  // Route the derived->base conversion structurally through the nested
  // base-subobject components ("@base@<id>") added by
  // get_base_components_methods, rather than adjusting a byte offset. For a
  // pointer we take the address of the subobject member; for an lvalue we
  // select the subobject member directly. Multi-level bases chain one hop
  // per CXXBaseSpecifier on the cast path. This is sound in ESBMC's
  // dereference model (no char* arithmetic). See #1866, #3894.
  bool routed = true;
  const bool ptr_mode = expr.type().is_pointer();

  // The address of a materialized temporary is never null.
  const bool needs_guard = ptr_mode && checked && !expr.is_address_of();
  const bool crosses_virtual_base =
    std::any_of(path_begin, path_end, [](const clang::CXXBaseSpecifier *spec) {
      return spec->isVirtual();
    });

  // A temporary is a complete object of its static class, so its virtual
  // bases are in its own storage and its expression is named once.
  const bool is_temporary =
    !operand_is_pure && (ptr_mode ? expr.is_address_of() : operand_is_prvalue);
  const exprt temporary = !is_temporary ? expr : ptr_mode ? expr.op0() : expr;

  // Otherwise the null guard and the route through a virtual base name a
  // side-effecting operand more than once, so it is evaluated once into a
  // temporary (#9373). An lvalue is bound by address.
  const bool bind_operand =
    !operand_is_pure && !is_temporary && (needs_guard || crosses_virtual_base);
  const bool by_address = bind_operand && !ptr_mode;
  exprt bound_value = by_address ? exprt(address_of_exprt(expr)) : expr;
  symbolt *bound = nullptr;
  if (bind_operand)
  {
    // A reference-typed temporary would be read as its referent, not as the
    // address it holds.
    if (is_lvalue_or_rvalue_reference(bound_value.type()))
      bound_value = typecast_exprt(
        bound_value, pointer_typet(bound_value.type().subtype()));
    const std::string path = expr.location().file().as_string();
    bound = &anon_symbol.new_symbol(
      context, bound_value.type(), path + "$derived_to_base$");
    get_default_symbol(
      *bound,
      get_modulename_from_path(path),
      bound_value.type(),
      bound->name,
      bound->id,
      expr.location());
    bound->lvalue = true;
  }
  const exprt operand = bound ? symbol_expr(*bound) : expr;
  const bool cur_is_pointer = ptr_mode || by_address;

  exprt cur = operand;
  for (const auto *it = path_begin; it != path_end; ++it)
  {
    const clang::CXXBaseSpecifier *spec = *it;
    const clang::CXXRecordDecl *base_decl =
      spec->getType()->getAsCXXRecordDecl();
    if (!base_decl)
    {
      routed = false;
      break;
    }
    std::string base_name;
    std::string base_id;
    get_decl_name(*base_decl, base_name, base_id);
    const symbolt *base_sym = context.find_symbol(base_id);
    if (!base_sym)
    {
      routed = false;
      break;
    }
    const typet base_t = symbol_typet(base_sym->id);
    const irep_idt comp = spec->isVirtual()
                            ? irep_idt(vbase_offset_name(base_id))
                            : irep_idt(base_subobject_name(base_id));
    // Only route structurally when the current class actually carries the
    // nested subobject: a hierarchy with a polymorphic virtual base keeps the
    // legacy flattened layout, so fall back to the plain typecast there.
    // A nested class's methods are converted while the enclosing class still
    // has no components, so its declaration decides instead (#14429).
    const typet cur_struct =
      ns.follow(cur_is_pointer ? cur.type().subtype() : cur.type());
    const bool has_subobject =
      cur_struct.id() == "incomplete_struct"
        ? derived && !flattens_virtual_bases(derived->getNumVBases() > 0)
        : cur_struct.is_struct() &&
            to_struct_type(cur_struct).has_component(comp);
    if (!has_subobject)
    {
      routed = false;
      break;
    }
    derived = base_decl;
    if (spec->isVirtual())
    {
      exprt shared;
      if (is_temporary)
        shared = address_of_exprt(
          member_exprt(temporary, vbase_storage_name(base_id), base_t));
      else
        shared = vbase_address(
          cur_is_pointer ? exprt(dereference_exprt(cur, cur.type())) : cur,
          base_id,
          base_t,
          true);
      cur = cur_is_pointer ? shared
                           : exprt(dereference_exprt(shared, shared.type()));
      continue;
    }
    if (cur_is_pointer)
    {
      // dereference_exprt(op, tp) types the node tp.subtype(): tp is the
      // pointer, not the pointee.
      dereference_exprt deref(cur, cur.type());
      member_exprt m(deref, comp, base_t);
      cur = address_of_exprt(m);
    }
    else
      cur = member_exprt(cur, comp, base_t);
  }

  if (routed)
  {
    // [conv.ptr]/3: a null pointer converts to a null pointer, not to the
    // base subobject's offset from null. CK_UncheckedDerivedToBase only
    // feeds member access, which is UB on null.
    if (needs_guard)
      cur = if_exprt(
        equality_exprt(operand, gen_zero(operand.type())),
        gen_zero(cur.type()),
        cur);
    if (by_address)
      cur = dereference_exprt(cur, cur.type());
    if (bound)
    {
      code_blockt body;
      code_declt decl(symbol_expr(*bound));
      decl.operands().push_back(bound_value);
      decl.location() = expr.location();
      body.move_to_operands(decl);
      code_expressiont result(cur);
      result.location() = expr.location();
      body.move_to_operands(result);
      side_effect_exprt stmt_expr("statement_expression", cur.type());
      stmt_expr.copy_to_operands(body);
      stmt_expr.location() = expr.location();
      cur = std::move(stmt_expr);
    }
    expr = std::move(cur);
    return;
  }

  // No @base@ path: the hierarchy kept the legacy flattened layout, where a
  // non-primary base's members sit at a non-zero displacement inside the
  // derived object. Left unadjusted, `this` in a base method addresses the
  // derived object's leading storage instead (#7025). Padding is not in
  // place until the adjust pass, so only mark the conversion here;
  // clang_c_adjust::adjust_derived_to_base resolves the displacement and
  // leaves the expression untouched when there is none.
  // A chain of unchecked casts overwrites the marker on the same node rather
  // than nesting, which is what we want: the unchecked fallback leaves the
  // expression's type alone, so the surviving outermost marker names the
  // final base and the displacement is computed in one hop.
  const typet &base_t = type.is_pointer() ? type.subtype() : type;
  if (base_t.id() == "symbol")
    expr.set("#derived_to_base", base_t.identifier());

  if (checked)
    // Preserve prior fallback: CK_DerivedToBase always typecast;
    // CK_UncheckedDerivedToBase was a no-op.
    gen_typecast(ns, expr, type);
}

bool clang_c_convertert::get_base_to_derived_member_pointer(
  const clang::CastExpr &,
  exprt &expr,
  const typet &type)
{
  expr = typecast_exprt(expr, type);
  return false;
}

bool clang_c_convertert::get_cast_expr(
  const clang::CastExpr &cast,
  exprt &new_expr)
{
  exprt expr;
  if (get_expr(*cast.getSubExpr(), expr))
    return true;

  typet type;
  if (get_type(cast.getType(), type))
    return true;

  switch (cast.getCastKind())
  {
  case clang::CK_LValueToRValue:
  {
    const bool is_volatile = cast.getSubExpr()->getType().isVolatileQualified();
    config.ansi_c.has_hidden_writes |= is_volatile;
    if (config.options.get_bool_option("volatile-check") && is_volatile)
    {
      locationt location;
      get_start_location_from_stmt(cast, location);
      const std::string path = location.file().as_string();
      symbolt &snapshot =
        anon_symbol.new_symbol(context, type, path + "$volatile_read$");
      get_default_symbol(
        snapshot,
        get_modulename_from_path(path),
        type,
        snapshot.name,
        snapshot.id,
        location);
      snapshot.file_local = true;

      // Keep the original access so pointer and bounds checks still apply.
      code_blockt body;
      code_declt load(symbol_expr(snapshot), expr);
      load.location() = location;
      body.move_to_operands(load);
      // Preserve bit-field widths before conversion (C11 6.7.2.1/10).
      exprt nondet = side_effect_exprt("nondet", expr.type());
      gen_typecast(ns, nondet, type);
      code_expressiont result(nondet);
      result.location() = location;
      body.move_to_operands(result);
      side_effect_exprt read("statement_expression", type);
      read.copy_to_operands(body);
      read.location() = std::move(location);
      expr = std::move(read);
    }
    gen_typecast(ns, expr, type);
    break;
  }

  case clang::CK_ArrayToPointerDecay:
  case clang::CK_FunctionToPointerDecay:
  case clang::CK_BuiltinFnToFnPtr:
    break;

  case clang::CK_UncheckedDerivedToBase:
  case clang::CK_DerivedToBase:
  {
    const clang::QualType source = cast.getSubExpr()->getType();
    convert_derived_to_base(
      expr,
      type,
      source->isPointerType() ? source->getPointeeCXXRecordDecl()
                              : source->getAsCXXRecordDecl(),
      cast.path_begin(),
      cast.path_end(),
      cast.getCastKind() == clang::CK_DerivedToBase,
      !cast.getSubExpr()->HasSideEffects(*ASTContext),
      cast.getSubExpr()->isPRValue());
    break;
  }

  case clang::CK_BaseToDerived:
  {
    // The inverse of the CK_DerivedToBase routing above: the source points at
    // a nested "@base@" subobject, so the result must be re-based to the start
    // of the derived object. The offset comes from ESBMC's own layout, but the
    // components are not padded until the adjust pass, so only mark the cast
    // here; clang_c_adjust::adjust_base_to_derived resolves it once the layout
    // is final. Marking is what separates a real downcast from a
    // reinterpret_cast between the same two types. See #1866, #3894.
    if (type.is_pointer())
    {
      typecast_exprt rebased(expr, type);
      rebased.set("#base_to_derived", true);
      expr = std::move(rebased);
    }
    else
    {
      // Reference form: clang strips the & from getType(), so `type` is the
      // record itself and the result stays an lvalue. Re-base through the
      // address and hand back *(Derived *)adjusted.
      typecast_exprt rebased{address_of_exprt(expr), pointer_typet(type)};
      rebased.set("#base_to_derived", true);
      expr = dereference_exprt(rebased, rebased.type());
    }
    break;
  }

  case clang::CK_UserDefinedConversion:
  case clang::CK_ConstructorConversion:

  case clang::CK_NoOp:

  case clang::CK_IntegralCast:
  case clang::CK_IntegralToBoolean:
  case clang::CK_IntegralToFloating:
  case clang::CK_IntegralToPointer:

  case clang::CK_FloatingToIntegral:
  case clang::CK_FloatingToBoolean:
  case clang::CK_FloatingCast:

  case clang::CK_ToVoid:
    gen_typecast(ns, expr, type);
    break;

  case clang::CK_PointerToBoolean:
  case clang::CK_PointerToIntegral:
  case clang::CK_BitCast:
  case clang::CK_LValueBitCast:
    // A decayed function designator still has code type until the adjust pass
    // takes its address, and gen_typecast silently drops a cast from it
    // (#10820).
    if (expr.type().is_code())
      expr = typecast_exprt(expr, type);
    else if (
      cast.getCastKind() == clang::CK_BitCast ||
      cast.getCastKind() == clang::CK_LValueBitCast)
      convert_bit_cast(ns, expr, type);
    else
      gen_typecast(ns, expr, type);
    break;

  // Member-pointer casts. ESBMC stores data-member pointers as plain pointers
  // carrying a "to-member" type attribute and tracks no per-class offset, so
  // BaseToDerived / Reinterpret reduce to an IR-level retag and
  // MemberPointerToBoolean to a non-zero check against the same gen_zero
  // value CK_NullToMemberPointer below produces. typecast_exprt is used
  // directly: c_typecastt::implicit_typecast_followed's to-member branch
  // dereferences expr.op0() assuming a literal &Class::member operand, which
  // segfaults when the operand is a variable of member-pointer type.
  case clang::CK_BaseToDerivedMemberPointer:
    if (get_base_to_derived_member_pointer(cast, expr, type))
      return true;
    break;

  case clang::CK_ReinterpretMemberPointer:
    expr = typecast_exprt(expr, type);
    break;

  case clang::CK_MemberPointerToBoolean:
  {
    exprt cmp("notequal", bool_type());
    cmp.copy_to_operands(expr, gen_zero(expr.type()));
    expr = std::move(cmp);
    break;
  }

  case clang::CK_AddressSpaceConversion:
  case clang::CK_NullToPointer:
  case clang::CK_NullToMemberPointer:
    expr = gen_zero(type);
    break;

  case clang::CK_ToUnion:
    gen_typecast_to_union(ns, expr, type);
    break;

  case clang::CK_VectorSplat:
    break;

#ifdef ESBMC_CHERI_CLANG
  case clang::CK_PointerToCHERICapability:
    /* An explicit __cheri_tocap means this value might be tagged. */
  case clang::CK_CHERICapabilityToPointer:
    /* both should not be generated in purecap mode */
    break;
#endif

  case clang::CK_AtomicToNonAtomic:
  case clang::CK_NonAtomicToAtomic:
    // get_type() strips _Atomic wrappers (clang::Type::Atomic case; see FIXME
    // there about irep2 representation), so source and target types are already
    // identical in ESBMC's IR. Both cast directions are no-ops.
    break;

  case clang::CK_FloatingRealToComplex:
  case clang::CK_IntegralRealToComplex:
  {
    // real → {real, 0} struct
    struct_exprt complex_expr(type);
    complex_expr.operands().push_back(expr);
    complex_expr.operands().push_back(gen_zero(expr.type()));
    expr = std::move(complex_expr);
    break;
  }

  case clang::CK_FloatingComplexToReal:
  case clang::CK_IntegralComplexToReal:
  {
    // complex → real part
    expr = member_exprt(expr, "real", type);
    break;
  }

  case clang::CK_FloatingComplexToBoolean:
  case clang::CK_IntegralComplexToBoolean:
  {
    // complex → bool: real != 0 || imag != 0
    const typet &elem_t = to_complex_type(expr.type()).base_type();
    exprt real_part = member_exprt(expr, "real", elem_t);
    exprt imag_part = member_exprt(expr, "imag", elem_t);
    exprt real_nz("notequal", bool_type());
    real_nz.copy_to_operands(real_part, gen_zero(elem_t));
    exprt imag_nz("notequal", bool_type());
    imag_nz.copy_to_operands(imag_part, gen_zero(elem_t));
    exprt result("or", bool_type());
    result.copy_to_operands(real_nz, imag_nz);
    expr = std::move(result);
    break;
  }

  case clang::CK_FloatingComplexCast:
  case clang::CK_IntegralComplexCast:
  case clang::CK_FloatingComplexToIntegralComplex:
  case clang::CK_IntegralComplexToFloatingComplex:
  {
    // complex → complex: cast each component to the target element type
    const typet &src_elem_t = to_complex_type(expr.type()).base_type();
    const typet &dst_elem_t = to_complex_type(type).base_type();
    exprt real_part = member_exprt(expr, "real", src_elem_t);
    exprt imag_part = member_exprt(expr, "imag", src_elem_t);
    gen_typecast(ns, real_part, dst_elem_t);
    gen_typecast(ns, imag_part, dst_elem_t);
    struct_exprt complex_expr(type);
    complex_expr.operands().push_back(real_part);
    complex_expr.operands().push_back(imag_part);
    expr = std::move(complex_expr);
    break;
  }

  case clang::CK_Dynamic:
    // Unreachable: clang_cpp_convertert::get_expr intercepts every
    // CXXDynamicCastExpr at CXXDynamicCastExprClass and routes it to
    // build_dynamic_cast. C source cannot produce CK_Dynamic at all, so
    // landing here means a programmer wired CXXDynamicCastExpr into
    // get_cast_expr — an invariant violation, not a user-facing error.
    assert(
      !"CK_Dynamic must be handled in the C++ frontend's "
      "CXXDynamicCastExprClass arm");
    abort();

  default:
  {
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    ross << "Conversion of unsupported clang cast operator: \"";
    ross << cast.getCastKindName() << "\" to expression"
         << "\n";
    cast.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }
  }

  new_expr = std::move(expr);
  return false;
}

bool clang_c_convertert::get_unary_operator_expr(
  const clang::UnaryOperator &uniop,
  exprt &new_expr)
{
  typet uniop_type;
  if (get_type(uniop.getType(), uniop_type))
    return true;

  exprt unary_sub;
  if (get_expr(*uniop.getSubExpr(), unary_sub))
    return true;

  switch (uniop.getOpcode())
  {
  case clang::UO_Plus:
    new_expr = exprt("unary+", uniop_type);
    break;

  case clang::UO_Minus:
    new_expr = exprt("unary-", uniop_type);
    break;

  case clang::UO_Not:
    new_expr = exprt("bitnot", uniop_type);
    break;

  case clang::UO_LNot:
    new_expr = exprt("not", bool_type());
    break;

  case clang::UO_PreInc:
    new_expr = side_effect_exprt("preincrement", uniop_type);
    break;

  case clang::UO_PreDec:
    new_expr = side_effect_exprt("predecrement", uniop_type);
    break;

  case clang::UO_PostInc:
    new_expr = side_effect_exprt("postincrement", uniop_type);
    break;

  case clang::UO_PostDec:
    new_expr = side_effect_exprt("postdecrement", uniop_type);
    break;

  case clang::UO_AddrOf:
    new_expr = exprt("address_of", uniop_type);
    break;

  case clang::UO_Deref:
    new_expr = exprt("dereference", uniop_type);
    break;

  case clang::UO_Extension:
    new_expr.swap(unary_sub);
    return false;

  case clang::UO_Real:
    new_expr = member_exprt(unary_sub, "real", uniop_type);
    return false;

  case clang::UO_Imag:
    new_expr = member_exprt(unary_sub, "imag", uniop_type);
    return false;

  default:
  {
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    ross << "Conversion of unsupported clang unary operator: \"";
    ross << clang::UnaryOperator::getOpcodeStr(uniop.getOpcode()).str()
         << "\" to expression"
         << "\n";
    uniop.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }
  }

  new_expr.operands().push_back(unary_sub);
  return false;
}

bool clang_c_convertert::get_binary_operator_expr(
  const clang::BinaryOperator &binop,
  exprt &new_expr)
{
  exprt lhs;
  if (get_expr(*binop.getLHS(), lhs))
    return true;

  exprt rhs;
  if (get_expr(*binop.getRHS(), rhs))
    return true;

  typet t;
  if (get_type(binop.getType(), t))
    return true;

  switch (binop.getOpcode())
  {
  case clang::BO_Add:
    if (t.is_floatbv())
      new_expr = exprt("ieee_add", t);
    else
      new_expr = exprt("+", t);
    break;

  case clang::BO_Sub:
    if (t.is_floatbv())
      new_expr = exprt("ieee_sub", t);
    else
      new_expr = exprt("-", t);
    break;

  case clang::BO_Mul:
    if (t.is_floatbv())
      new_expr = exprt("ieee_mul", t);
    else
      new_expr = exprt("*", t);
    break;

  case clang::BO_Div:
    if (t.is_floatbv())
      new_expr = exprt("ieee_div", t);
    else
      new_expr = exprt("/", t);
    break;

  case clang::BO_Shl:
    new_expr = exprt("shl", t);
    break;

  case clang::BO_Shr:
    // C11 6.5.7p3: the operands are promoted and the result has the type of
    // the promoted left operand, which is `t`. IREP2 has no signedness-
    // agnostic shift, and the choice cannot be made after conversion without
    // redoing that promotion (scope-clang-c-irep2.md §72), so make it here
    // where clang has already applied it.
    new_expr = exprt(t.id() == "unsignedbv" ? "lshr" : "ashr", t);
    break;

  case clang::BO_Rem:
    new_expr = exprt("mod", t);
    break;

  case clang::BO_And:
    new_expr = exprt("bitand", t);
    break;

  case clang::BO_Xor:
    new_expr = exprt("bitxor", t);
    break;

  case clang::BO_Or:
    new_expr = exprt("bitor", t);
    break;

  case clang::BO_LT:
    new_expr = exprt("<", bool_type());
    break;

  case clang::BO_GT:
    new_expr = exprt(">", bool_type());
    break;

  case clang::BO_LE:
    new_expr = exprt("<=", bool_type());
    break;

  case clang::BO_GE:
    new_expr = exprt(">=", bool_type());
    break;

  case clang::BO_EQ:
    new_expr = exprt("=", bool_type());
    break;

  case clang::BO_NE:
    new_expr = exprt("notequal", bool_type());
    break;

  case clang::BO_LAnd:
    new_expr = exprt("and", bool_type());
    break;

  case clang::BO_LOr:
    new_expr = exprt("or", bool_type());
    break;

  case clang::BO_Assign:
    // If we use code_assignt, it will reserve two operands,
    // and the copy_to_operands method call at the end of
    // this method will put lhs and rhs in positions 2 and 3,
    // instead of 0 and 1 :/
    new_expr = side_effect_exprt("assign", t);
    break;

  case clang::BO_Comma:
    new_expr = exprt("comma", t);
    break;

  case clang::BO_PtrMemI:
  case clang::BO_PtrMemD:
    new_expr = exprt("ptr_mem", t);
    break;

  // C++20 three-way comparison `a <=> b`. Build a dedicated irep node
  // with id "<=>"; migrate.cpp lowers it to cmp_three_way2t, and the
  // SMT backend expands it to the ITE chain (less/equivalent/greater)
  // with the operands captured once.  Per [expr.spaceship] in N4861.
  case clang::BO_Cmp:
    new_expr = exprt(exprt::i_cmp_three_way, t);
    break;

  default:
  {
    const clang::CompoundAssignOperator &compop =
      static_cast<const clang::CompoundAssignOperator &>(binop);
    return get_compound_assign_expr(compop, new_expr);
  }
  }

  if (binop.getType()->isVectorType() && binop.isComparisonOp())
  {
    get_vector_comparison(binop, new_expr.id(), lhs, rhs, t, new_expr);
    return false;
  }

  new_expr.copy_to_operands(lhs, rhs);
  return false;
}

// Clang types a vector comparison as a vector of lane masks: all ones where the
// relation holds, zero elsewhere (#7897). Relations are boolean, so compare
// lane by lane. A lane reads its operand again, so anything but a symbol or a
// constant is first bound to a local of a statement expression: replicating a
// call would evaluate it once per lane (also for a `pure` callee, which clang
// reports as side-effect free), and replicating a dereference puts an index
// over it that the dereference machinery rejects. A local of the enclosing
// block would be static in a mem-initializer and shared by recursive calls.
void clang_c_convertert::get_vector_comparison(
  const clang::BinaryOperator &binop,
  irep_idt relation,
  exprt lhs,
  exprt rhs,
  const typet &type,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(binop, location);

  code_blockt bindings;
  auto bind = [&](exprt &op) {
    if (op.is_symbol() || op.is_constant())
      return;
    const std::string path = location.file().as_string();
    symbolt &tmp = anon_symbol.new_symbol(
      context,
      op.type(),
      path + ":" + location.get_line().as_string() + "$vector-cmp$");
    get_default_symbol(
      tmp,
      get_modulename_from_path(path),
      op.type(),
      tmp.name,
      tmp.id,
      location);
    tmp.file_local = true;

    code_declt decl(symbol_expr(tmp));
    decl.copy_to_operands(op);
    decl.location() = location;
    bindings.move_to_operands(decl);
    op = symbol_expr(tmp);
  };
  bind(lhs);
  bind(rhs);

  auto lane = [](const exprt &op, const exprt &i) {
    return op.type().is_vector() ? index_exprt(op, i, op.type().subtype()) : op;
  };

  const typet &mask_type = type.subtype();
  // A true lane is all ones, which for a _Bool lane is 1: from_integer(-1) has
  // no bool representation and yields nil.
  const exprt set = mask_type.is_bool() ? static_cast<exprt>(true_exprt())
                                        : from_integer(-1, mask_type);
  new_expr = gen_zero(type);
  for (size_t i = 0; i < new_expr.operands().size(); i++)
  {
    const exprt index = from_integer(i, index_type());
    exprt holds(relation, bool_type());
    holds.copy_to_operands(lane(lhs, index), lane(rhs, index));
    new_expr.operands()[i] = if_exprt(holds, set, gen_zero(mask_type));
  }

  if (bindings.operands().empty())
    return;

  code_expressiont value;
  value.op0() = new_expr;
  bindings.move_to_operands(value);
  side_effect_exprt stmt_expr("statement_expression", type);
  stmt_expr.move_to_operands(bindings);
  new_expr.swap(stmt_expr);
}

bool clang_c_convertert::get_compound_assign_expr(
  const clang::CompoundAssignOperator &compop,
  exprt &new_expr)
{
  switch (compop.getOpcode())
  {
  case clang::BO_AddAssign:
    new_expr = side_effect_exprt("assign+");
    break;

  case clang::BO_SubAssign:
    new_expr = side_effect_exprt("assign-");
    break;

  case clang::BO_MulAssign:
    new_expr = side_effect_exprt("assign*");
    break;

  case clang::BO_DivAssign:
    new_expr = side_effect_exprt("assign_div");
    break;

  case clang::BO_RemAssign:
    new_expr = side_effect_exprt("assign_mod");
    break;

  case clang::BO_ShlAssign:
    new_expr = side_effect_exprt("assign_shl");
    break;

  case clang::BO_ShrAssign:
    new_expr = side_effect_exprt("assign_shr");
    break;

  case clang::BO_AndAssign:
    new_expr = side_effect_exprt("assign_bitand");
    break;

  case clang::BO_XorAssign:
    new_expr = side_effect_exprt("assign_bitxor");
    break;

  case clang::BO_OrAssign:
    new_expr = side_effect_exprt("assign_bitor");
    break;

  default:
  {
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    ross << "Conversion of unsupported clang binary operator: \"";
    ross << compop.getOpcodeStr().str() << "\" to expression"
         << "\n";
    compop.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }
  }

  exprt lhs;
  if (get_expr(*compop.getLHS(), lhs))
    return true;

  exprt rhs;
  if (get_expr(*compop.getRHS(), rhs))
    return true;

  if (get_type(compop.getType(), new_expr.type()))
    return true;

  if (!lhs.type().is_pointer())
  {
    // C11 6.5.16.2p3: `E1 op= E2` is equivalent to `E1 = E1 op (E2)`, so the
    // operation runs in the type the usual arithmetic conversions produce, not
    // in E1's. Narrowing E2 to E1's type makes the overflow claim on a narrow
    // E1 unfalsifiable, and can turn a valid divisor into zero (#6589).
    typet computation_type;
    if (get_type(compop.getComputationResultType(), computation_type))
      return true;

    // C11 6.5.7p3 is the exception: a shift promotes its operands
    // independently and takes its result from the left one, so E2 is a bit
    // count, not a value in the computation type. clang has already promoted
    // it, and casting it here reinterprets the count in any computation type
    // that is not integer-compatible (#6924).
    const clang::BinaryOperatorKind opcode = compop.getOpcode();
    if (opcode != clang::BO_ShlAssign && opcode != clang::BO_ShrAssign)
      gen_typecast(ns, rhs, computation_type);
    new_expr.add("computation_type") = computation_type;
  }

  // IREP2 has no signedness-agnostic shift, and the choice cannot be made after
  // conversion without redoing the promotion (scope-clang-c-irep2.md §72, §76).
  // Mirror adjust_side_effect_assignment: for `E1 >>= E2` the kind follows E1's
  // own type, per C11 6.5.16.2p3's rewrite to `E1 = E1 >> E2`.
  if (new_expr.statement() == "assign_shr")
  {
    const typet lhs_type = ns.follow(lhs.type());
    if (lhs_type.id() == "unsignedbv")
      new_expr.statement("assign_lshr");
    // A _Bool is promoted to int.
    else if (lhs_type.id() == "signedbv" || lhs_type.is_bool())
      new_expr.statement("assign_ashr");
  }

  new_expr.copy_to_operands(lhs, rhs);
  return false;
}

// A load has nothing to write, and test_and_set/clear name the byte they write
// (a nonzero "set" value, and 0) rather than taking it as an operand, so these
// four carry only the pointer and the memory order.
static bool atomic_has_value_operand(clang::AtomicExpr::AtomicOp op)
{
  switch (op)
  {
  case clang::AtomicExpr::AO__c11_atomic_load:
  case clang::AtomicExpr::AO__atomic_load_n:
#if CLANG_VERSION_MAJOR >= 20
  case clang::AtomicExpr::AO__atomic_test_and_set:
  case clang::AtomicExpr::AO__atomic_clear:
#endif
    return false;
  default:
    return true;
  }
}

bool clang_c_convertert::get_atomic_expr(
  const clang::AtomicExpr &atm,
  exprt &new_expr)
{
  // We're going to create a fake function call
  side_effect_expr_function_callt fake_call;

  // Get the type
  typet t;
  if (get_type(atm.getType(), t))
    return true;
  fake_call.type() = t;

  // get the name
  std::string name;
  switch (atm.getOp())
  {
  case clang::AtomicExpr::AO__c11_atomic_init:
    name = "__c11_atomic_init";
    break;

  case clang::AtomicExpr::AO__c11_atomic_load:
    name = "__c11_atomic_load";
    break;

  case clang::AtomicExpr::AO__c11_atomic_store:
    name = "__c11_atomic_store";
    break;

  case clang::AtomicExpr::AO__c11_atomic_exchange:
    name = "__c11_atomic_exchange";
    break;

  case clang::AtomicExpr::AO__c11_atomic_compare_exchange_strong:
    name = "__c11_atomic_compare_exchange_strong";
    break;

  case clang::AtomicExpr::AO__c11_atomic_compare_exchange_weak:
    name = "__c11_atomic_compare_exchange_weak";
    break;

  case clang::AtomicExpr::AO__c11_atomic_fetch_add:
    name = "__c11_atomic_fetch_add";
    break;

  case clang::AtomicExpr::AO__c11_atomic_fetch_sub:
    name = "__c11_atomic_fetch_sub";
    break;

  case clang::AtomicExpr::AO__c11_atomic_fetch_and:
    name = "__c11_atomic_fetch_and";
    break;

  case clang::AtomicExpr::AO__c11_atomic_fetch_or:
    name = "__c11_atomic_fetch_or";
    break;

  case clang::AtomicExpr::AO__c11_atomic_fetch_xor:
    name = "__c11_atomic_fetch_xor";
    break;

  case clang::AtomicExpr::AO__atomic_load:
    name = "__atomic_load";
    break;

  case clang::AtomicExpr::AO__atomic_load_n:
    name = "__atomic_load_n";
    break;

  case clang::AtomicExpr::AO__atomic_store:
    name = "__atomic_store";
    break;

  case clang::AtomicExpr::AO__atomic_store_n:
    name = "__atomic_store_n";
    break;

  case clang::AtomicExpr::AO__atomic_exchange:
    name = "__atomic_exchange";
    break;

  case clang::AtomicExpr::AO__atomic_exchange_n:
    name = "__atomic_exchange_n";
    break;

  case clang::AtomicExpr::AO__atomic_compare_exchange:
    name = "__atomic_compare_exchange";
    break;

  case clang::AtomicExpr::AO__atomic_compare_exchange_n:
    name = "__atomic_compare_exchange_n";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_add:
    name = "__atomic_fetch_add";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_sub:
    name = "__atomic_fetch_sub";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_and:
    name = "__atomic_fetch_and";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_or:
    name = "__atomic_fetch_or";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_xor:
    name = "__atomic_fetch_xor";
    break;

  case clang::AtomicExpr::AO__atomic_fetch_nand:
    name = "__atomic_fetch_nand";
    break;

  case clang::AtomicExpr::AO__atomic_add_fetch:
    name = "__atomic_add_fetch";
    break;

  case clang::AtomicExpr::AO__atomic_sub_fetch:
    name = "__atomic_sub_fetch";
    break;

  case clang::AtomicExpr::AO__atomic_and_fetch:
    name = "__atomic_and_fetch";
    break;

  case clang::AtomicExpr::AO__atomic_or_fetch:
    name = "__atomic_or_fetch";
    break;

  case clang::AtomicExpr::AO__atomic_xor_fetch:
    name = "__atomic_xor_fetch";
    break;

  case clang::AtomicExpr::AO__atomic_nand_fetch:
    name = "__atomic_nand_fetch";
    break;

#if CLANG_VERSION_MAJOR >= 20
  case clang::AtomicExpr::AO__atomic_test_and_set:
    name = "__atomic_test_and_set";
    break;

  case clang::AtomicExpr::AO__atomic_clear:
    name = "__atomic_clear";
    break;
#endif

  default:
    log_error("Unknown Atomic expression");
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    atm.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }

  // Get Arguments, ptr is never nullptr
  exprt ptr;
  if (get_expr(*atm.getPtr(), ptr))
    return true;

  fake_call.arguments().push_back(ptr);

  // Val1
  if (atomic_has_value_operand(atm.getOp()))
  {
    exprt val1;
    if (get_expr(*atm.getVal1(), val1))
      return true;

    fake_call.arguments().push_back(val1);
  }

  // Val2
  if (atm.getOp() == clang::AtomicExpr::AO__atomic_exchange || atm.isCmpXChg())
  {
    exprt val2;
    if (get_expr(*atm.getVal2(), val2))
      return true;

    fake_call.arguments().push_back(val2);
  }

  // Weak
  if (
    atm.getOp() == clang::AtomicExpr::AO__atomic_compare_exchange ||
    atm.getOp() == clang::AtomicExpr::AO__atomic_compare_exchange_n)
  {
    exprt weak;
    if (get_expr(*atm.getWeak(), weak))
      return true;

    fake_call.arguments().push_back(weak);
  }

  if (atm.getOp() != clang::AtomicExpr::AO__c11_atomic_init)
  {
    exprt order;
    if (get_expr(*atm.getOrder(), order))
      return true;

    fake_call.arguments().push_back(order);
  }

  if (atm.isCmpXChg())
  {
    exprt order_fail;
    if (get_expr(*atm.getOrderFail(), order_fail))
      return true;

    fake_call.arguments().push_back(order_fail);
  }

  fake_call.function() = symbol_exprt("c:@F@" + name, t);
  fake_call.function().name(name);
  new_expr.swap(fake_call);
  return false;
}

/* The input operand tied to `output` by a matching constraint ("0" or
 * "[name]"), which starts in the same register; -1 if there is none. */
static int tied_input(const clang::GCCAsmStmt &asm_stmt, unsigned output)
{
  const std::string number = std::to_string(output);
  const std::string name = "[" + asm_stmt.getOutputName(output).str() + "]";
  for (unsigned i = 0; i < asm_stmt.getNumInputs(); ++i)
  {
    const std::string constraint(asm_stmt.getInputConstraint(i));
    if (constraint == number || (name != "[]" && constraint == name))
      return i;
  }
  return -1;
}

bool clang_c_convertert::get_gcc_asm_stmt(
  const clang::GCCAsmStmt &asm_stmt,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(asm_stmt, location);

  // ESBMC does not interpret the assembly text, so an output operand may hold
  // any value afterwards. An empty template runs no instruction: a "+"
  // operand then keeps its value, and an output tied to an input gets the
  // input's value.
  const bool no_code =
    asm_stmt.generateAsmString(*ASTContext).find_first_not_of(" \t\n") ==
    std::string::npos;

  code_blockt block;
  for (unsigned i = 0; i < asm_stmt.getNumOutputs(); ++i)
  {
    if (no_code && asm_stmt.isOutputPlusConstraint(i))
      continue;

    exprt output;
    if (get_expr(*asm_stmt.getOutputExpr(i), output))
      return true;

    exprt value = side_effect_expr_nondett(output.type());
    const int input = no_code ? tied_input(asm_stmt, i) : -1;
    if (input >= 0)
    {
      if (get_expr(*asm_stmt.getInputExpr(input), value))
        return true;
      gen_typecast(ns, value, output.type());
    }

    code_assignt assign(output, value);
    assign.location() = location;
    block.move_to_operands(assign);
  }

  // Havocking all memory is not modeled; an empty template writes none.
  for (unsigned i = 0; !no_code && i < asm_stmt.getNumClobbers(); ++i)
    if (std::string(asm_stmt.getClobber(i)) == "memory")
      log_warning(
        "{}: memory that inline assembly writes under a \"memory\" clobber "
        "is not modeled and keeps its old value",
        location.as_string());

  if (block.operands().empty())
    new_expr = code_skipt();
  else
    new_expr = std::move(block);
  return false;
}

bool clang_c_convertert::get_member_expr(
  const clang::MemberExpr &memb,
  exprt &new_expr)
{
  typet comp_type;
  if (get_type(*memb.getMemberDecl()->getType(), comp_type))
    return true;
  size_flexible_array_member(*memb.getMemberDecl(), comp_type);

  if (
    const auto *bitfield = memb.getSourceBitField();
    bitfield && wrap_bitfield_type_if_needed(*bitfield, comp_type))

    return true;

  std::string id;
  std::string name;
  get_decl_name(*memb.getMemberDecl(), name, id);

  if (!is_member_decl_static(memb))
  {
    exprt base;
    base.make_nil();
    const auto *const var =
      llvm::dyn_cast<clang::DeclRefExpr>(memb.getBase()->IgnoreParens());
    if (
      const auto *vd =
        llvm::dyn_cast_or_null<clang::VarDecl>(var ? var->getDecl() : nullptr);
      vd && !memb.isArrow() &&
      llvm::isa<clang::FieldDecl>(memb.getMemberDecl()) &&
      get_flexible_object(*vd, base))
      return true;
    if (base.is_not_nil())
      comp_type = to_struct_type(base.type()).component_type(id);
    else if (get_expr(*memb.getBase(), base))
      return true;

    assert(!id.empty());
    // for MemberExpr referring to struct field (or method in case of C++ class)
    new_expr = member_exprt(base, id, comp_type);
  }
  else
  {
    // for static members, use the member decl symbol directly
    // without making a member_exprt, e.g.
    // If the member_exprt refers to a class static member, then
    // replace "OBJECT.MyStatic = 1" with "MyStatic = 1;"
    new_expr = symbol_exprt(id, comp_type);
    new_expr.name(name);
  }
  return false;
}

void clang_c_convertert::get_default_symbol(
  symbolt &symbol,
  irep_idt module_name,
  typet type,
  irep_idt name,
  irep_idt id,
  locationt location)
{
  symbol.mode = mode;
  symbol.module = module_name;
  symbol.location = std::move(location);
  symbol.set_type(std::move(type));
  symbol.name = name;
  symbol.id = id;
}

std::string clang_c_convertert::get_decl_name(const clang::NamedDecl &nd)
{
  if (const clang::IdentifierInfo *identifier = nd.getIdentifier())
    return identifier->getName().str();

  std::string name;
  llvm::raw_string_ostream rso(name);
  nd.printName(rso);
  return rso.str();
}

std::string
getFullyQualifiedName(const clang::QualType &t, const clang::ASTContext &c)
{
  clang::PrintingPolicy Policy(c.getPrintingPolicy());
  Policy.SuppressScope = false;
  Policy.AnonymousTagLocations = true;
  Policy.PolishForDeclaration = true;
  Policy.SuppressUnwrittenScope = true;
  return clang::TypeName::getFullyQualifiedName(t, c, Policy);
}

// Function-local declarations reachable from template arguments. Their
// printed names omit the enclosing function, so a specialisation over one
// prints like a specialisation over any other of the same name.
static void collect_local_decls(
  llvm::ArrayRef<clang::TemplateArgument> args,
  std::vector<const clang::NamedDecl *> &out);

static void collect_local_decls(
  clang::QualType t,
  std::vector<const clang::NamedDecl *> &out)
{
  t = t.getCanonicalType();
  for (;;)
  {
    if (const auto *ref = t->getAs<clang::ReferenceType>())
      t = ref->getPointeeType();
    else if (const auto *ptr = t->getAs<clang::PointerType>())
      t = ptr->getPointeeType();
    else if (const clang::ArrayType *arr = t->getAsArrayTypeUnsafe())
      t = arr->getElementType();
    else if (const auto *mp = t->getAs<clang::MemberPointerType>())
    {
      const clang::CXXRecordDecl *cls = mp->getMostRecentCXXRecordDecl();
      if (cls && cls->getParentFunctionOrMethod())
        out.push_back(cls);
      t = mp->getPointeeType();
    }
    else
      break;
  }
  if (const auto *fn = t->getAs<clang::FunctionProtoType>())
  {
    collect_local_decls(fn->getReturnType(), out);
    for (clang::QualType param : fn->getParamTypes())
      collect_local_decls(param, out);
    return;
  }
  const clang::TagDecl *td = t->getAsTagDecl();
  if (!td)
    return;
  if (td->getParentFunctionOrMethod())
    out.push_back(td);
  if (
    const auto *cs = llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(td))
    collect_local_decls(cs->getTemplateArgs().asArray(), out);
}

static void collect_local_decls(
  llvm::ArrayRef<clang::TemplateArgument> args,
  std::vector<const clang::NamedDecl *> &out)
{
  for (const clang::TemplateArgument &arg : args)
    switch (arg.getKind())
    {
    case clang::TemplateArgument::Pack:
      collect_local_decls(arg.getPackAsArray(), out);
      break;
    case clang::TemplateArgument::Type:
      collect_local_decls(arg.getAsType(), out);
      break;
    case clang::TemplateArgument::Declaration:
      if (arg.getAsDecl()->getParentFunctionOrMethod())
        out.push_back(arg.getAsDecl());
      break;
    default:
      break;
    }
}

// Keeps a record name identifier-shaped: goto2c prints it as a C tag, and
// reformat_class_name splits it on ':'.
static std::string identifier_suffix(const std::string &text)
{
  std::string out;
  for (char c : text)
    out += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
  return out;
}

/// The USR generator gives up on some C++20 declarations: a specialisation
/// over a class-type template argument, its members and parameters, and the
/// template parameter object that argument names. Their mangled names still
/// identify them; a parameter is named after its function.
bool clang_c_convertert::get_mangled_id(
  const clang::NamedDecl &nd,
  std::string &id)
{
  if (const auto *pd = llvm::dyn_cast<clang::ParmVarDecl>(&nd))
  {
    const auto *fn =
      llvm::dyn_cast_or_null<clang::FunctionDecl>(pd->getDeclContext());
    std::string fn_id;
    if (!fn || !get_mangled_id(*fn, fn_id))
      return false;
    id = fn_id + "@" + pd->getNameAsString() +
         "::" + std::to_string(pd->getFunctionScopeIndex());
    return true;
  }

  clang::GlobalDecl gd;
  if (const auto *ctor = llvm::dyn_cast<clang::CXXConstructorDecl>(&nd))
    gd = clang::GlobalDecl(ctor, clang::Ctor_Complete);
  else if (const auto *dtor = llvm::dyn_cast<clang::CXXDestructorDecl>(&nd))
    gd = clang::GlobalDecl(dtor, clang::Dtor_Complete);
  else if (const auto *fd = llvm::dyn_cast<clang::FunctionDecl>(&nd))
    gd = clang::GlobalDecl(fd);
#if CLANG_VERSION_MAJOR >= 12
  else if (llvm::isa<clang::TemplateParamObjectDecl>(nd))
    gd = clang::GlobalDecl(&nd);
#endif
  else
    return false;

  std::unique_ptr<clang::MangleContext> mangler(
    ASTContext->createMangleContext());
  if (!mangler->shouldMangleDeclName(&nd))
    return false;
  std::string mangled;
  llvm::raw_string_ostream os(mangled);
  mangler->mangleName(gd, os);
  os.flush();
  id = "c:@" + mangled;
  return true;
}

/// Several C files are merged into one AST, and every file that includes a
/// header gets its own copy of an internal-linkage function or variable the
/// header defines -- the importer does not merge those -- but the USR names
/// the header, so the copies and their locals shared one symbol. The first
/// copy keeps its id, so single-file programs are unchanged; each later one
/// is numbered, and its locals follow it.
std::string
clang_c_convertert::header_internal_suffix(const clang::NamedDecl &nd)
{
  const clang::DeclContext *fn_ctx = nd.getParentFunctionOrMethod();
  const auto *owner = fn_ctx ? llvm::dyn_cast<clang::NamedDecl>(
                                 clang::Decl::castFromDeclContext(fn_ctx))
                             : &nd;
  const auto *var = llvm::dyn_cast_or_null<clang::VarDecl>(owner);
  if (
    !owner || (!llvm::isa<clang::FunctionDecl>(owner) && !var) ||
    (var && var->isLocalVarDecl()) || owner->isExternallyVisible())
    return "";

  clang::SmallString<128> owner_usr;
  if (clang::index::generateUSRForDecl(owner, owner_usr))
    return "";
  std::vector<const clang::Decl *> &copies =
    internal_copies[owner_usr.str().str()];
  const clang::Decl *canon = owner->getCanonicalDecl();
  auto it = std::find(copies.begin(), copies.end(), canon);
  const std::size_t index = it - copies.begin();
  if (it == copies.end())
    copies.push_back(canon);
  return index == 0 ? "" : "@tu" + std::to_string(index);
}

/* An unnamed record inside a template is a distinct type in every
 * instantiation, but file, line and column are shared by all of them. Records
 * named by location alone would collide: get_struct_union_class() finds the
 * first instantiation's symbol and returns early, so a later closure's
 * operator() has no body (#6969) and a later union has the wrong members.
 * Returns the innermost enclosing specialisation, which tells them apart and
 * which clang's own USRs for the record's methods already carry. A member
 * function of a class template (#7528) and the operator() of an enclosing
 * lambda (#7529) carry no arguments themselves, so walk all the way out. */
static const clang::NamedDecl *specialised_context(const clang::Decl &decl)
{
  for (const clang::DeclContext *dc = decl.getDeclContext(); dc;
       dc = dc->getParent())
  {
    if (
      const auto *cs =
        llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(dc))
      return cs;
    const auto *fn = llvm::dyn_cast<clang::FunctionDecl>(dc);
    if (!fn)
      continue;
    const auto *method = llvm::dyn_cast<clang::CXXMethodDecl>(fn);
    if (
      fn->getTemplateSpecializationArgs() ||
      (method &&
       llvm::isa<clang::ClassTemplateSpecializationDecl>(method->getParent())))
      return fn;
  }
  return nullptr;
}

std::string
clang_c_convertert::later_tag_suffix(const clang::RecordDecl &record)
{
  const clang::RecordDecl *definition = record.getDefinition();
  if (!definition || !later_tags.count(definition))
    return "";
  return "_at_" + identifier_suffix(get_decl_location_name(*definition));
}

void clang_c_convertert::get_decl_name(
  const clang::NamedDecl &nd,
  std::string &name,
  std::string &id)
{
  id = name = get_decl_name(nd);

  switch (nd.getKind())
  {
  // ParamVarDecl, we can safely ignore them
  case clang::Decl::ParmVar:
    if (name.empty())
      return;
    break;

  case clang::Decl::Field:
    if (name.empty())
    {
      // Anonymous fields, generate a name based on the field index
      const clang::FieldDecl &fd = static_cast<const clang::FieldDecl &>(nd);
      name =
        std::string(anon_field_prefix) + std::to_string(fd.getFieldIndex());
      id = name;
    }
    return;

  case clang::Decl::IndirectField:
    if (name.empty())
    {
      // Anonymous fields, generate a name based on the field index
      const clang::IndirectFieldDecl &fd =
        static_cast<const clang::IndirectFieldDecl &>(nd);
      name = "__anon_indirect_field_" +
             std::to_string(fd.getAnonField()->getFieldIndex());
      id = name;
      return;
    }
    break;

  case clang::Decl::Record:
  case clang::Decl::CXXRecord:
  case clang::Decl::ClassTemplateSpecialization:
  {
    const clang::RecordDecl &rd = static_cast<const clang::RecordDecl &>(nd);
    std::string kind_name = rd.getKindName().str();

    // Checking if it is not a typedef, but the tag name is empty. If so we give
    // it a new unique name based on its location
    if (
      rd.getCanonicalDecl()->getNameAsString().empty() &&
      !rd.getCanonicalDecl()->getTypedefNameForAnonDecl())
    {
      name = kind_name + " __anon_" + kind_name + "_at_" +
             get_decl_location_name(rd);

      if (const auto *qualifier = specialised_context(rd))
      {
        std::string parent_name;
        std::string parent_id;
        get_decl_name(*qualifier, parent_name, parent_id);
        name += "_" + parent_id;
      }

      /* Everything a macro expands reports the expansion location, so two
       * lambdas in one macro body share a file, line and column and the second
       * reuses the first's record (esbmc/esbmc#7530). Their spelling locations
       * inside the macro body differ, so add that offset. Clang's lambda
       * mangling number does not help: it is 0 for both. */
      const clang::SourceLocation dloc = rd.getLocation();
      if (dloc.isMacroID() && sm)
      {
        const clang::SourceLocation spelling = sm->getSpellingLoc(dloc);
        name += "_m" + std::to_string(sm->getFileOffset(spelling));
      }

      std::replace(name.begin(), name.end(), '.', '_');
    }
    else if (
      rd.getCanonicalDecl()->getNameAsString().empty() &&
      rd.getCanonicalDecl()->getTypedefNameForAnonDecl())
    {
#if CLANG_VERSION_MAJOR >= 22
      std::string tag_name = getFullyQualifiedName(
        ASTContext->getTypeDeclType(llvm::cast<clang::TypeDecl>(&rd)),
        *ASTContext);
#else
      std::string tag_name =
        getFullyQualifiedName(ASTContext->getTagDeclType(&rd), *ASTContext);
#endif
      name = kind_name + " __anon_typedef_" + tag_name + "_at_" +
             get_decl_location_name(rd);
      std::replace(name.begin(), name.end(), '.', '_');
    }
    else
#if CLANG_VERSION_MAJOR >= 22
      name = kind_name + " " +
             getFullyQualifiedName(
               ASTContext->getTypeDeclType(llvm::cast<clang::TypeDecl>(&rd)),
               *ASTContext);
#else
      name =
        getFullyQualifiedName(ASTContext->getTagDeclType(&rd), *ASTContext);
#endif

    /* A local class's qualified name omits the function it is declared in,
     * so same-named local classes in two functions, two blocks, or two
     * instantiations of one function template shared a single record. The
     * definition's location keeps a forward declaration on the same id, and
     * the raw encoding of a macro location, unique per expanded token,
     * separates blocks from one macro expansion, nested ones included. */
    const auto *fn = llvm::dyn_cast_or_null<clang::FunctionDecl>(
      rd.getParentFunctionOrMethod());
    if (fn && !rd.getCanonicalDecl()->getNameAsString().empty())
    {
      const clang::RecordDecl *def = rd.getDefinition();
      const clang::TagDecl &at = def ? *def : *rd.getCanonicalDecl();
      std::string fn_name;
      std::string fn_id;
      get_decl_name(*fn, fn_name, fn_id);
      locationt location_begin;
      get_location_from_decl(at, location_begin);
      std::string suffix = fn_id + "_" + location_begin.line().as_string() +
                           "_" + location_begin.column().as_string();
      if (at.getLocation().isMacroID())
        suffix += "_m" + std::to_string(at.getLocation().getRawEncoding());
      name += "_at_" + identifier_suffix(suffix);
    }

    name += later_tag_suffix(rd);

    // A specialisation, or a member of one, over a local declaration.
    std::vector<const clang::NamedDecl *> locals;
    for (const clang::DeclContext *dc = &rd; dc; dc = dc->getParent())
      if (
        const auto *cs =
          llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(dc))
        collect_local_decls(cs->getTemplateArgs().asArray(), locals);
    for (const clang::NamedDecl *local : locals)
    {
      std::string local_name;
      std::string local_id;
      get_decl_name(*local, local_name, local_id);
      name += "_of_" + identifier_suffix(local_id);
    }

    id = "tag-" + name;
    return;
  }

  case clang::Decl::Var:
    if (name.empty())
    {
      // Anonymous variable, generate a name based on the location,
      // see regression union1
      const clang::VarDecl &vd = static_cast<const clang::VarDecl &>(nd);
      name = "__anon_var_at_" + get_decl_location_name(vd);
      id = getFullyQualifiedName(vd.getType(), *ASTContext);
      // The type prints alike in every instantiation of a function template.
      if (const auto *context = specialised_context(vd))
      {
        std::string context_name;
        std::string context_id;
        get_decl_name(*context, context_name, context_id);
        id += "_" + context_id;
      }
      return;
    }
    break;
  default:
    if (name.empty())
    {
      std::ostringstream oss;
      llvm::raw_os_ostream ross(oss);
      enable_ast_dump_colors(ross, *ASTContext);
      nd.dump(ross);
      ross.flush();
      log_error("Declaration has an empty name:\n{}", oss.str());
      abort();
    }
  }

  clang::SmallString<128> DeclUSR;
  if (!clang::index::generateUSRForDecl(&nd, DeclUSR))
  {
    id = DeclUSR.str().str() + header_internal_suffix(nd);
    /* A local variable's USR is its expansion offset, so two declared by one
     * macro expansion shared a symbol. The spelling offset does not separate
     * an inner macro expanded twice inside one outer expansion, but each
     * expanded token has its own macro location. A block-scope extern names
     * the global, so it keeps the global's id. */
    const auto *vd = llvm::dyn_cast<clang::VarDecl>(&nd);
    if (
      vd && vd->isLocalVarDecl() && !vd->hasExternalStorage() &&
      vd->getLocation().isMacroID())
      id += "_m" + std::to_string(vd->getLocation().getRawEncoding());
    return;
  }

  if (get_mangled_id(nd, id))
    return;

  // Otherwise, abort
  std::ostringstream oss;
  llvm::raw_os_ostream ross(oss);
  enable_ast_dump_colors(ross, *ASTContext);
  ross << "Unable to generate the USR for:\n";
  nd.dump(ross);
  ross.flush();
  log_error("{}", oss.str());
  abort();
}

void clang_c_convertert::get_start_location_from_stmt(
  const clang::Stmt &stmt,
  locationt &location)
{
  sm = &ASTContext->getSourceManager();

  std::string function_name;

  if (current_functionDecl)
    function_name = get_decl_name(*current_functionDecl);

  clang::PresumedLoc PLoc;
  // Not the whole range: the end of a case label is found by walking the
  // labels nested in it.
  get_presumed_location(stmt.getBeginLoc(), PLoc);

  set_location(PLoc, function_name, location);
}

void clang_c_convertert::get_final_location_from_stmt(
  const clang::Stmt &stmt,
  locationt &location)
{
  sm = &ASTContext->getSourceManager();

  std::string function_name;

  if (current_functionDecl)
    function_name = get_decl_name(*current_functionDecl);

  clang::PresumedLoc PLoc;
  get_presumed_location(stmt.getSourceRange().getEnd(), PLoc);

  set_location(PLoc, function_name, location);
}

void clang_c_convertert::get_location_from_decl(
  const clang::Decl &decl,
  locationt &location)
{
  sm = &ASTContext->getSourceManager();

  std::string function_name;

  if (decl.getDeclContext()->isFunctionOrMethod())
  {
    const clang::FunctionDecl &funcd =
      static_cast<const clang::FunctionDecl &>(*decl.getDeclContext());

    function_name = get_decl_name(funcd);
  }

  clang::PresumedLoc PLoc;
  get_presumed_location(decl.getSourceRange().getBegin(), PLoc);

  set_location(PLoc, function_name, location);
}

std::string clang_c_convertert::get_decl_location_name(const clang::Decl &decl)
{
  locationt location;
  get_location_from_decl(decl, location);
  return location.file().as_string() + "_" + location.function().as_string() +
         "_" + location.line().as_string() + "_" +
         location.column().as_string();
}

void clang_c_convertert::get_presumed_location(
  const clang::SourceLocation &loc,
  clang::PresumedLoc &PLoc)
{
  if (!sm)
    return;

  clang::SourceLocation FileLoc = sm->getFileLoc(loc);
  bool use_line_directives = true;
  /* Do not use #line directives, because the GraphML witness format appearently
   * wants to use the physical line in the pre-processed .i file; at least
   * CPAchecker and UAutomizer do. */
  if (
    config.options.get_bool_option("sv-comp") &&
    !config.options.get_bool_option("validate-violation-witness"))
    use_line_directives = false;
  PLoc = sm->getPresumedLoc(FileLoc, use_line_directives);
}

void clang_c_convertert::set_location(
  clang::PresumedLoc &PLoc,
  std::string &function_name,
  locationt &location)
{
  if (PLoc.isInvalid())
  {
    location.set_file("<invalid sloc>");
    return;
  }

  const unsigned line = PLoc.getLine();
  const unsigned column = PLoc.getColumn();
  const char *filename = PLoc.getFilename();

  // Hot path: consecutive AST nodes almost always share file+function (and
  // often line+column for compiler-generated decls and macro expansions).
  // Reuse the previous locationt's dt (irept assignment is a refcount bump)
  // rather than building a fresh irep with 4 named_sub entries — that
  // path dominated peak heap on large benchmarks (168 MB / 2M detatches
  // on a 590 KB ECA program).
  if (
    last_loc_valid && line == last_loc_line && column == last_loc_column &&
    last_loc_function == function_name && last_loc_filename == filename)
  {
    location = last_loc;
    return;
  }

  // Share each field equal to the previous location's rather than build a
  // fresh node per AST node (#10190).
  auto reuse = [&](const char *field, bool same) {
    if (same)
      location.set(field, last_loc.find(field));
    return same;
  };
  if (!reuse("line", last_loc_valid && line == last_loc_line))
    location.set_line(line);
  if (!reuse("file", last_loc_valid && last_loc_filename == filename))
    location.set_file(filename);
  auto [col, inserted] = column_nodes.try_emplace(column);
  if (inserted)
    col->second.id(std::to_string(column));
  location.set("column", col->second);
  if (
    !function_name.empty() &&
    !reuse("function", last_loc_valid && last_loc_function == function_name))
    location.set_function(function_name);

  last_loc = location;
  last_loc_line = line;
  last_loc_column = column;
  last_loc_filename = filename;
  last_loc_function = function_name;
  last_loc_valid = true;
}

bool clang_c_convertert::process_record_layout_attributes(
  const clang::RecordDecl &rd,
  typet &t) const
{
  if (!rd.hasAttrs())
    return false;

  for (const auto &attr : rd.getAttrs())
  {
    switch (attr->getKind())
    {
    case clang::attr::Packed:
      t.set("packed", true);
      break;

    /* clang models `#pragma pack(n)` as MaxFieldAlignmentAttr, not as
     * attr::Packed: it caps every member's alignment at n bytes, and n == 1 is
     * exactly what attr::Packed means. */
    case clang::attr::MaxFieldAlignment:
    {
      const auto &mattr =
        static_cast<const clang::MaxFieldAlignmentAttr &>(*attr);
      const unsigned bytes = mattr.getAlignment() / config.ansi_c.char_width;
      if (bytes == 1)
        t.set("packed", true);
      else if (bytes > 1)
        t.set("max_field_alignment", bytes);
      break;
    }

    case clang::attr::Aligned:
      if (
        process_aligned_attribute(
          static_cast<const clang::AlignedAttr &>(*attr), t))
        return true;
      break;

    default:
      break;
    }
  }

  return false;
}

bool clang_c_convertert::process_aligned_attribute(
  const clang::AlignedAttr &aattr,
  typet &t) const
{
  unsigned alignment_bits = aattr.getAlignment(*ASTContext);

  // Clang should report alignment in bits; require a non-zero multiple of
  // `char_width` to safely convert to bytes. If this is not the case, emit a
  // diagnostic.
  if (alignment_bits == 0 || alignment_bits % config.ansi_c.char_width != 0)
  {
    log_error(
      "unsupported or invalid aligned attribute: expected non-zero "
      "multiple of {} bits, got {} bits",
      config.ansi_c.char_width,
      alignment_bits);
    return true;
  }
  const unsigned alignment = alignment_bits / config.ansi_c.char_width;
  t.set("alignment", constant_exprt(BigInt(alignment), size_type()));
  return false;
}

bool clang_c_convertert::check_alignment_attributes(
  const clang::FieldDecl *field,
  struct_typet::componentt &comp)
{
  if (field->hasAttrs())
  {
    const auto &attrs = field->getAttrs();
    for (const auto &attr : attrs)
    {
      if (attr->getKind() == clang::attr::Aligned)
      {
        const clang::AlignedAttr &aattr =
          static_cast<const clang::AlignedAttr &>(*attr);

        if (process_aligned_attribute(aattr, comp.type()))
          return true;
      }
    }
  }
  return false;
}

bool clang_c_convertert::is_field_global_storage(const clang::FieldDecl *field)
{
  if (const clang::VarDecl *nd = llvm::dyn_cast<clang::VarDecl>(field))
    return nd->hasGlobalStorage();

  return false;
}

bool clang_c_convertert::perform_virtual_dispatch(const clang::MemberExpr &)
{
  // It just can't happen in C
  return false;
}

bool clang_c_convertert::is_fd_virtual_or_overriding(
  const clang::FunctionDecl &)
{
  // It just can't happen in C
  return false;
}

bool clang_c_convertert::get_vft_binding_expr(
  const clang::MemberExpr &,
  exprt &)
{
  log_error(
    "MemberExpr call to virtual/overriding function cannot happen in C");
  abort();
  return true;
}

void clang_c_convertert::get_ref_to_struct_type(typet &type)
{
  /*
   * For some special cases, we need to get a symbol type referring to
   * a struct/union/class type so that we don't have to copy it, e.g.
   * A pointer to an object of class BLAH would have:
   * * type: pointer
   *   * subtype: symbol
   *      * identifier: tag-BLAH
   * instead of copying the struct type:
   * * type: pointer
   *   * subtype: struct
   *      * tag: BLAH
   *      * components:
   *        * <BLAH components 0,1,2,3...>
   *      * methods:
   *        * <BLAH method 0,1,2,3...>
   */
  if (type.is_struct() || type.is_union())
  {
    struct_union_typet t = to_struct_union_type(type);
    type = symbol_typet(tag_prefix + t.tag().as_string());
  }
}

bool clang_c_convertert::is_aggregate_type(const clang::QualType &)
{
  return false;
}

bool clang_c_convertert::is_member_decl_static(const clang::MemberExpr &member)
{
  // follow the MemberExpr node (might be nested) to check
  // whether it's ultimately referring to a static member decl
  // which is essentially a VarDecl with static life time
  // Note that in a nested MemberExpr node, e.g. `X.Y.data`
  // `getMemberDecl` will give the ultimate MemberDecl representing `data`.
  if (member.getMemberDecl()->getKind() == clang::Decl::Var)
  {
    const clang::VarDecl &vd =
      static_cast<const clang::VarDecl &>(*member.getMemberDecl());
    return (vd.getStorageClass() == clang::SC_Static) || vd.hasGlobalStorage();
  }

  return false;
}

bool clang_c_convertert::get_APValue_expr(
  const clang::APValue &value,
  exprt &new_expr,
  const clang::QualType *type_ptr)
{
  const clang::QualType type = type_ptr ? *type_ptr : clang::QualType();
  switch (value.getKind())
  {
  case clang::APValue::LValue:
  {
    // This is probably a string constant
    clang::APValue::LValueBase base = value.getLValueBase();
    assert(base.is<const clang::Expr *>());
    const clang::Expr *expr = base.get<const clang::Expr *>();
    if (get_expr(*expr, new_expr))
      return true;
    break;
  }

  case clang::APValue::Int:
  {
    const llvm::APSInt &Int = value.getInt();
    const unsigned width = Int.getBitWidth();
    llvm::SmallString<40> digits;
    Int.toString(digits, 10);
    const BigInt v = string2integer(std::string(digits));
    const typet t = Int.isUnsigned() ? typet(unsignedbv_typet(width))
                                     : typet(signedbv_typet(width));
    new_expr = constant_exprt(integer2binary(v, width), integer2string(v), t);
    break;
  }

  case clang::APValue::Struct:
  {
    // Lower a constexpr struct value (e.g. C++20 std::strong_ordering::less)
    // to a struct exprt. Bases come first, then fields, mirroring how
    // ESBMC flattens base sub-objects into the struct components.
    if (type.isNull())
      return true;
    typet t;
    if (get_type(type, t))
      return true;
    t = get_complete_type(t, ns);
    if (!t.is_struct())
      return true;
    new_expr = gen_zero(t);

    const auto *cxxrd = type->getAsCXXRecordDecl();
    const auto *rd = type->getAsRecordDecl();
    unsigned op_idx = 0;

    if (cxxrd)
    {
      unsigned base_idx = 0;
      for (const clang::CXXBaseSpecifier &base : cxxrd->bases())
      {
        if (base_idx >= value.getStructNumBases())
          break;
        exprt sub;
        clang::QualType bt = base.getType();
        if (get_APValue_expr(value.getStructBase(base_idx), sub, &bt))
          return true;
        if (op_idx < new_expr.operands().size())
          new_expr.operands().at(op_idx) = sub;
        ++base_idx;
        ++op_idx;
      }
    }

    if (rd)
    {
      unsigned field_idx = 0;
      for (const clang::FieldDecl *fd : rd->fields())
      {
        if (field_idx >= value.getStructNumFields())
          break;
        exprt sub;
        clang::QualType ft = fd->getType();
        if (get_APValue_expr(value.getStructField(field_idx), sub, &ft))
          return true;
        if (op_idx < new_expr.operands().size())
          new_expr.operands().at(op_idx) = sub;
        ++field_idx;
        ++op_idx;
      }
    }
    break;
  }

  /*
    case clang::APValue::None:
    case clang::APValue::Indeterminate:
    case clang::APValue::Float:
    case clang::APValue::FixedPoint:
    case clang::APValue::Vector:
    case clang::APValue::Array:
    case clang::APValue::Union:
    case clang::APValue::AddrLabelDiff:
    case clang::APValue::MemberPointer:
    */
  default:
    log_error("Unsupported APValue expression");
    std::ostringstream oss;
    llvm::raw_os_ostream ross(oss);
    enable_ast_dump_colors(ross, *ASTContext);
    value.dump(ross, *ASTContext);
    ross.flush();
    log_error("{}", oss.str());
    return true;
  }

  return false;
}
