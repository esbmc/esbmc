#include <util/base/compiler_defs.h>
// Remove warnings from Clang headers
CC_DIAGNOSTIC_PUSH()
CC_DIAGNOSTIC_IGNORE_LLVM_CHECKS()
#include <clang/Basic/Version.inc>
#include <clang/AST/Attr.h>
#include <clang/AST/DeclCXX.h>
#include <clang/AST/DeclFriend.h>
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/Expr.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/QualTypeNames.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/RecordLayout.h>
#include <clang/AST/Type.h>
#include <clang/Index/USRGeneration.h>
#include <clang/Frontend/ASTUnit.h>
#include <clang/AST/ParentMapContext.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/Support/SaveAndRestore.h>
#include <llvm/Support/raw_os_ostream.h>
#include <clang-c-frontend/clang_ast_dump.h>
CC_DIAGNOSTIC_POP()

#include <clang-cpp-frontend/clang_cpp_convert.h>
#include <clang-cpp-frontend/clang_cpp_exception_id.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <fmt/core.h>
#include <clang-c-frontend/typecast.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/lang/exception_specification.h>
#include <util/expr/string_constant.h>
#include <util/expr/symbolic_types.h>
#include <clang-c-frontend/clang_c_base_layout.h>
#include <util/symtab/base_subobject.h>

clang_cpp_convertert::clang_cpp_convertert(
  contextt &_context,
  std::unique_ptr<clang::ASTUnit> &_AST,
  irep_idt _mode)
  : clang_c_convertert(_context, _AST, _mode)
{
}

bool clang_cpp_convertert::get_decl(const clang::Decl &decl, exprt &new_expr)
{
  new_expr = code_skipt();

  switch (decl.getKind())
  {
  case clang::Decl::LinkageSpec:
  {
    const clang::LinkageSpecDecl &lsd =
      static_cast<const clang::LinkageSpecDecl &>(decl);

    for (auto *decl : lsd.decls())
      if (get_decl(*decl, new_expr))
        return true;
    break;
  }

  case clang::Decl::CXXRecord:
  {
    const clang::CXXRecordDecl &cxxrd =
      static_cast<const clang::CXXRecordDecl &>(decl);

    if (get_struct_union_class(cxxrd))
      return true;

    break;
  }

  case clang::Decl::CXXConstructor:
  case clang::Decl::CXXMethod:
  case clang::Decl::CXXDestructor:
  case clang::Decl::CXXConversion:
  {
    const clang::CXXMethodDecl &cxxmd =
      static_cast<const clang::CXXMethodDecl &>(decl);

    assert(llvm::dyn_cast<clang::TemplateDecl>(&cxxmd) == nullptr);
    if (get_method(cxxmd, new_expr))
      return true;

    break;
  }

  case clang::Decl::Namespace:
  {
    const clang::NamespaceDecl &namesd =
      static_cast<const clang::NamespaceDecl &>(decl);

    for (auto *decl : namesd.decls())
      if (get_decl(*decl, new_expr))
        return true;

    break;
  }

  case clang::Decl::FunctionTemplate:
  {
    const clang::FunctionTemplateDecl &fd =
      static_cast<const clang::FunctionTemplateDecl &>(decl);

    if (get_template_decl(&fd, true, new_expr))
      return true;
    break;
  }

  case clang::Decl::ClassTemplateSpecialization:
  {
    const clang::ClassTemplateSpecializationDecl &cd =
      static_cast<const clang::ClassTemplateSpecializationDecl &>(decl);

    if (get_struct_union_class(cd))
      return true;
    break;
  }

  case clang::Decl::VarTemplate:
  {
    const clang::VarTemplateDecl &vd =
      static_cast<const clang::VarTemplateDecl &>(decl);

    if (get_template_decl(&vd, false, new_expr))
      return true;
    break;
  }

  case clang::Decl::Friend:
  {
    const clang::FriendDecl &fd = static_cast<const clang::FriendDecl &>(decl);

    if (
      (fd.getFriendDecl() != nullptr) &&
      get_decl(*fd.getFriendDecl(), new_expr))
      return true;
    break;
  }

  // We can ignore any these declarations
  case clang::Decl::ClassTemplate:
  case clang::Decl::ClassTemplatePartialSpecialization:
  case clang::Decl::VarTemplatePartialSpecialization:
  case clang::Decl::Using:
  case clang::Decl::UsingEnum:
  case clang::Decl::UsingPack:
  case clang::Decl::UsingShadow:
  case clang::Decl::ConstructorUsingShadow:
  case clang::Decl::UsingDirective:
  case clang::Decl::TypeAlias:
  case clang::Decl::NamespaceAlias:
  case clang::Decl::AccessSpec:
  case clang::Decl::UnresolvedUsingValue:
  case clang::Decl::UnresolvedUsingTypename:
  case clang::Decl::TypeAliasTemplate:
    break;

  default:
    return clang_c_convertert::get_decl(decl, new_expr);
  }

  return false;
}

// The types of the nullptr template arguments in @p args, which print as a
// bare `nullptr` whatever their type.
static bool print_nullptr_arg_types(
  llvm::ArrayRef<clang::TemplateArgument> args,
  llvm::raw_ostream &os)
{
  bool found = false;
  for (const clang::TemplateArgument &arg : args)
    if (arg.getKind() == clang::TemplateArgument::Pack)
      found |= print_nullptr_arg_types(arg.getPackAsArray(), os);
    else if (arg.getKind() == clang::TemplateArgument::NullPtr)
    {
      os << "(nullptr:" << arg.getNullPtrType().getCanonicalType().getAsString()
         << ")";
      found = true;
    }
  return found;
}

// clang's USR spells a member-pointer type and a nullptr template argument as
// nothing, so f<int A::*> and f<long B::*>, the members of W<int A::*> and
// W<long B::*>, overloads f(int A::*) and f(long B::*), and g<(int *)nullptr>
// and g<(long *)nullptr> share one id and the last body converted wins.
static std::string
usr_gap_suffix(const clang::Decl &decl, const clang::ASTContext &ctx)
{
  std::string args;
  llvm::raw_string_ostream os(args);
  const clang::PrintingPolicy policy = ctx.getPrintingPolicy();
  bool has_nullptr = false;
  auto print = [&](llvm::ArrayRef<clang::TemplateArgument> list) {
    clang::printTemplateArgumentList(os, list, policy);
    has_nullptr |= print_nullptr_arg_types(list, os);
  };
  for (const clang::Decl *d = &decl; !llvm::isa<clang::TranslationUnitDecl>(d);
       d = clang::Decl::castFromDeclContext(d->getDeclContext()))
  {
    if (const auto *fd = llvm::dyn_cast<clang::FunctionDecl>(d))
    {
      if (const auto *targs = fd->getTemplateSpecializationArgs())
        print(targs->asArray());
      os << "(" << fd->getType().getCanonicalType().getAsString(policy) << ")";
    }
    else if (
      const auto *cs =
        llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(d))
      print(cs->getTemplateArgs().asArray());
    else if (
      const auto *vs = llvm::dyn_cast<clang::VarTemplateSpecializationDecl>(d))
      print(vs->getTemplateArgs().asArray());
  }
  os.flush();
  return has_nullptr || args.find("::*") != std::string::npos ? "#" + args : "";
}

void clang_cpp_convertert::get_decl_name(
  const clang::NamedDecl &nd,
  std::string &name,
  std::string &id)
{
  id = name = clang_c_convertert::get_decl_name(nd);
  std::string id_suffix = "";

  switch (nd.getKind())
  {
  case clang::Decl::CXXConstructor:
    if (name.empty())
    {
      // Anonymous constructor, generate a name based on the location
      name = "__anon_constructor_at_" + get_decl_location_name(nd);
      std::replace(name.begin(), name.end(), '.', '_');
      // "id" will be derived from USR so break instead of return here
      break;
    }
    break;

  case clang::Decl::Decomposition:
  {
    // C++17 structured binding holder: synthesise a stable name from
    // location since the DecompositionDecl is unnamed in the source.
    // Clang's USR generator does not handle DecompositionDecl, so derive
    // the id from the location too rather than falling through.
    name = "__decomp_at_" + get_decl_location_name(nd);
    std::replace(name.begin(), name.end(), '.', '_');
    id = "c:@" + name;
    return;
  }
  case clang::Decl::ParmVar:
  {
    const clang::ParmVarDecl &pd = static_cast<const clang::ParmVarDecl &>(nd);
    // If the parameter is unnamed, it will be handled by
    // `name_param_and_continue`, but not here.
    if (!name.empty())
    {
      /* Add the parameter index to the name and id to avoid name clashes.
       * Consider the following example:
       * ```
       * template <typename... f> int e(f... g) {return 0;};
       * int d = e(1, 2.0);
       * ```
       * The two parameters in the function e will have the same name and id
       * because clang does not differentiate between them. This will cause
       * the second parameter to overwrite the first in the symbol table which
       * causes all kinds of problems. To avoid this, we append the parameter
       * index to the name and id.
       */
      name += "::" + std::to_string(pd.getFunctionScopeIndex());
      id_suffix = "::" + std::to_string(pd.getFunctionScopeIndex());
      break;
    }
    // Unnamed parameter of an inheriting constructor (`using Base::Base;`).
    // Sema synthesises these params without identifiers; we still need a
    // stable name so the inheriting ctor body can forward them.
    if (
      const auto *ctor = llvm::dyn_cast_or_null<clang::CXXConstructorDecl>(
        pd.getParentFunctionOrMethod());
      ctor && ctor->isInheritingConstructor())

    {
      std::string parent_name;
      std::string parent_id;
      get_decl_name(*ctor, parent_name, parent_id);
      std::string suffix = "::p" + std::to_string(pd.getFunctionScopeIndex());
      name = parent_name + suffix;
      id = parent_id + suffix;
      return;
    }

    clang_c_convertert::get_decl_name(nd, name, id);
    return;
  }

  default:
    clang_c_convertert::get_decl_name(nd, name, id);
    if (id.starts_with("c:"))
      id += usr_gap_suffix(nd, *ASTContext);
    /* A lambda's operator(), __invoke and conversion-operator USRs name the
     * enclosing specialisation but not the closure, so siblings in one
     * instantiation share an id and the last body converted wins (#7499); the
     * closure's own id is already unique (#6976). Constructors take the case
     * above and need none -- their USR spells the class "(lambda at f:l:c)". */
    if (
      const auto *md = llvm::dyn_cast<clang::CXXMethodDecl>(&nd);
      md && md->getParent()->isLambda())
    {
      std::string closure_name;
      std::string closure_id;
      get_decl_name(*md->getParent(), closure_name, closure_id);
      id += "@" + closure_id;
    }
    return;
  }

  clang::SmallString<128> DeclUSR;
  if (!clang::index::generateUSRForDecl(&nd, DeclUSR))
  {
    // A parameter follows its function: the internal-linkage instantiations
    // over two lambdas of one function share a USR (#11769).
    id = DeclUSR.str().str() + usr_gap_suffix(nd, *ASTContext) +
         header_internal_suffix(nd) + id_suffix;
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
bool clang_cpp_convertert::get_type(
  const clang::QualType &q_type,
  typet &new_type)
{
  return clang_c_convertert::get_type(q_type, new_type);
}

bool clang_cpp_convertert::get_type(
  const clang::Type &the_type,
  typet &new_type)
{
  switch (the_type.getTypeClass())
  {
  case clang::Type::SubstTemplateTypeParm:
  {
    const clang::SubstTemplateTypeParmType &substmpltt =
      static_cast<const clang::SubstTemplateTypeParmType &>(the_type);

    if (get_type(substmpltt.getReplacementType(), new_type))
      return true;
    break;
  }

  case clang::Type::TemplateSpecialization:
  {
    const clang::TemplateSpecializationType &templSpect =
      static_cast<const clang::TemplateSpecializationType &>(the_type);

    if (get_type(templSpect.desugar(), new_type))
      return true;
    break;
  }

  case clang::Type::MemberPointer:
  {
    const clang::MemberPointerType &mpt =
      static_cast<const clang::MemberPointerType &>(the_type);

    typet sub_type;
    if (get_type(mpt.getPointeeType(), sub_type))
      return true;

    // The type of &Derived::x keeps the qualifier as written, even when x is a
    // member of Base; only the canonical type names Base ([expr.unary.op]/3).
    const auto &canonical = static_cast<const clang::MemberPointerType &>(
      *mpt.getCanonicalTypeInternal());

    typet class_type;
#if CLANG_VERSION_MAJOR >= 22
    // Member-pointer qualifier is always a class type; assert before the
    // (asserting) getAsType() call so a violation surfaces here.
    assert(
      canonical.getQualifier().getKind() ==
      clang::NestedNameSpecifier::Kind::Type);
    if (get_type(*canonical.getQualifier().getAsType(), class_type))
      return true;
#elif CLANG_VERSION_MAJOR >= 21
    if (get_type(*canonical.getQualifier()->getAsType(), class_type))
      return true;
#else
    if (get_type(*canonical.getClass(), class_type))
      return true;
#endif

    new_type = gen_pointer_type(sub_type);
    if (!mpt.isMemberFunctionPointer())
      new_type.set("to-member", class_type);
    break;
  }

  case clang::Type::RValueReference:
  {
    const clang::RValueReferenceType &rvrt =
      static_cast<const clang::RValueReferenceType &>(the_type);

    typet sub_type;
    if (get_type(rvrt.getPointeeType(), sub_type))
      return true;

    // This is done similarly to lvalue reference.
    if (sub_type.is_struct() || sub_type.is_union())
    {
      struct_union_typet t = to_struct_union_type(sub_type);
      sub_type = symbol_typet(tag_prefix + t.tag().as_string());
    }

    if (rvrt.getPointeeType().isConstQualified())
      sub_type.cmt_constant(true);

    new_type = gen_pointer_type(sub_type);
    new_type.set("#rvalue_reference", true);

    break;
  }

#if CLANG_VERSION_MAJOR >= 14
  case clang::Type::Using:
  {
    const clang::UsingType &ut =
      static_cast<const clang::UsingType &>(the_type);

    if (get_type(ut.desugar(), new_type))
      return true;

    break;
  }
#endif

  default:
    return clang_c_convertert::get_type(the_type, new_type);
  }

  return false;
}

bool clang_cpp_convertert::get_var(const clang::VarDecl &vd, exprt &new_expr)
{
  // Only convert instantiated variables
  if (vd.getDeclContext()->isDependentContext())
    return false;

  return clang_c_convertert::get_var(vd, new_expr);
}

bool clang_cpp_convertert::get_method_declaration(
  const clang::CXXMethodDecl &md,
  const symbolt *&symbol)
{
  std::string name;
  std::string id;
  get_decl_name(md, name, id);
  symbol = context.find_symbol(id);
  if (symbol)
    return false;

  code_typet type;
  if (get_function_signature(md, type))
    return true;

  if (is_ConstructorOrDestructor(md))
    annotate_ctor_dtor_rtn_type(md, type.return_type());

  locationt location;
  get_location_from_decl(md, location);

  symbolt declaration;
  get_default_symbol(
    declaration,
    get_modulename_from_path(location.file().as_string()),
    type,
    name,
    id,
    location);
  declaration.lvalue = true;
  declaration.is_extern = md.getStorageClass() == clang::SC_Extern ||
                          md.getStorageClass() == clang::SC_PrivateExtern;
  declaration.file_local = md.getStorageClass() == clang::SC_Static;
  symbol = context.move_symbol_to_context(declaration);
  return false;
}

bool clang_cpp_convertert::get_method(
  const clang::CXXMethodDecl &md,
  exprt &new_expr)
{
  // Only convert instantiated functions/methods not depending on a template
  // parameter
  if (md.isDependentContext())
    return false;

  // Don't convert if implicit, unless it's a constructor/destructor/
  // Copy assignment Operator/Move assignment Operator
  // A compiler-generated default ctor/dtor is considered implicit, but we have
  // to parse it.
  // A captureless lambda's conversion-to-function-pointer operator and the
  // static invoker it returns are implicit too, and skipping them left the
  // conversion bodyless, so the pointer it yielded was invalid (issue #4077).
  // A defaulted operator<=> declares a defaulted operator== as well
  // ([class.compare.default]).
  if (
    md.isImplicit() && !is_ConstructorOrDestructor(md) &&
    !is_CopyOrMoveOperator(md) && !md.isLambdaStaticInvoker() &&
    md.getOverloadedOperator() != clang::OO_EqualEqual &&
    !(md.getParent()->isLambda() && llvm::isa<clang::CXXConversionDecl>(md)))
    return false;

  if (clang_c_convertert::get_function(md, new_expr))
    return true;

  if (annotate_class_method(md, new_expr))
    return true;

  return false;
}

bool clang_cpp_convertert::get_struct_union_class(const clang::RecordDecl &rd)
{
  // Only convert RecordDecl not depending on a template parameter
  if (rd.isDependentContext())
    return false;

  return clang_c_convertert::get_struct_union_class(rd);
}

/* A data member of empty class type takes one byte ([intro.object]/8) unless
 * it is [[no_unique_address]]. */
static bool is_empty_class_member(
  const clang::FieldDecl &field,
  const clang::ASTContext &ctx)
{
  const clang::CXXRecordDecl *rd = field.getType()->getAsCXXRecordDecl();
  return rd && rd->isEmpty() && !field.isZeroSize(ctx);
}

bool clang_cpp_convertert::get_struct_union_class_fields(
  const clang::RecordDecl &rd,
  struct_union_typet &type)
{
  // Note: If a struct is defined inside an extern C, it will be a RecordDecl

  // pull bases in
  if (
    const auto *cxxrd = llvm::dyn_cast<clang::CXXRecordDecl>(&rd);
    cxxrd && (cxxrd->bases_begin() != cxxrd->bases_end()))

  {
    base_map bases;
    if (get_base_map(*cxxrd, bases))
      return true;
    get_base_components_methods(bases, type, cxxrd->getNumVBases() > 0, *cxxrd);
  }

  // Parse the fields
  for (auto const &field : rd.fields())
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

    if (annotate_class_field(*field, type, comp))
      return true;

    // add_padding reserves the byte such a member occupies (#2180).
    if (is_empty_class_member(*field, *ASTContext))
      comp.set("#empty_class_member", true);

    type.components().push_back(comp);
  }

  return false;
}

/// Whether \p decl is a field or a virtual method, which are added before the
/// other members, or the implicit class node that refers to the class itself.
static bool is_added_already(const clang::Decl &decl)
{
  switch (decl.getKind())
  {
  case clang::Decl::Field:
    return true;
  case clang::Decl::CXXRecord:
    return decl.isImplicit();
  case clang::Decl::CXXMethod:
    return llvm::cast<clang::CXXMethodDecl>(decl).isVirtual();
  default:
    return false;
  }
}

bool clang_cpp_convertert::get_struct_union_class_methods_decls(
  const clang::RecordDecl &recordd,
  typet &type)
{
  // Note: If a struct is defined inside an extern C, it will be a RecordDecl

  const clang::CXXRecordDecl *cxxrd =
    llvm::dyn_cast<clang::CXXRecordDecl>(&recordd);
  if (cxxrd == nullptr)
    return false;

  /*
   * Order of converting methods:
   *  1. convert virtual methods. We also need to add:
   *    a). virtual table type
   *    b). virtual pointers
   *  2. instantiate virtual tables
   */

  // skip unions as they don't have virtual methods
  if (!recordd.isUnion())
  {
    assert(type.is_struct());
    if (get_struct_class_virtual_methods(*cxxrd, to_struct_type(type)))
      return true;
    if (is_complete_class(to_struct_type(type)))
      return false;
  }

  // Iterate over the declarations stored in this context
  for (const auto &decl : cxxrd->decls())
  {
    if (is_added_already(*decl))
      continue;

    struct_typet::componentt comp;

    if (
      const clang::FunctionTemplateDecl *ftd =
        llvm::dyn_cast<clang::FunctionTemplateDecl>(decl))
    {
      for (auto *spec : ftd->specializations())
      {
        if (get_template_decl_specialization(spec, true, comp))
          return true;

        // Add only if it isn't static
        if (spec->getStorageClass() != clang::SC_Static)
          to_struct_type(type).methods().push_back(comp);
      }

      continue;
    }
    else
    {
      if (get_decl(*decl, comp))
        return true;
    }

    // This means that we probably just parsed nested class,
    // don't add it to the class
    // TODO: The condition based on "skip" below doesn't look quite right.
    //       Need to use a proper logic to confirm a nested class, e.g.
    //       decl->getParent() == recordd, where recordd is the class
    //       we are currently dealing with
    if (comp.is_code() && to_code(comp).statement() == "skip")
      continue;

    if (
      const clang::CXXMethodDecl *cxxmd =
        llvm::dyn_cast<clang::CXXMethodDecl>(decl))
    {
      // Add only if it isn't static
      if (!cxxmd->isStatic())
      {
        assert(type.is_struct() || type.is_union());
        to_struct_type(type).methods().push_back(comp);
      }
      else
      {
        log_error("static method is not supported in {}", __func__);
        abort();
      }
    }
  }

  has_vptr_component = false;

  return false;
}

// Substitute every "new_object" placeholder in @p dest with @p object
// (mirrors goto_convertt::replace_new_object, which is not visible here).
static void replace_new_object_with(const exprt &object, exprt &dest)
{
  if (dest.id() == "new_object")
    dest = object;
  else
    Forall_operands (it, dest)
      replace_new_object_with(object, *it);
}

// The aligned forms take std::align_val_t last
// ([basic.stc.dynamic.deallocation]/3).
static bool is_aligned_deallocation(const clang::FunctionDecl &op_del)
{
  const unsigned n = op_del.getNumParams();
  return n >= 2 && op_del.getParamDecl(n - 1)->getType()->isAlignValT();
}

// Pick the deallocation function goto-conversion can actually call for a
// delete-expression, or null to leave it on the built-in path (github #6494).
// Clang resolves `delete p` to the C++14 sized form whenever one is declared,
// and both sized forms are declared implicitly -- so a program that replaces
// only `operator delete(void *)`, by far the most common shape, resolves to a
// sized form it never defined. The default sized form's behaviour is to call
// `operator delete(ptr)` ([new.delete.single]), so follow it to the
// replacement the program did supply.
static const clang::FunctionDecl *resolve_deallocation_function(
  const clang::FunctionDecl *op_del,
  bool array_form)
{
  if (!op_del)
    return nullptr;

  // The user-placement forms also take two parameters, but want a tag rather
  // than the byte count this lowering supplies; the array form has no byte
  // count to give, since the element size it knows is not the whole array's.
  const bool aligned = is_aligned_deallocation(*op_del);
  const unsigned unsized_params = aligned ? 2 : 1;
  const bool sized = !array_form &&
                     op_del->getNumParams() == unsized_params + 1 &&
                     op_del->getParamDecl(1)->getType()->isIntegerType();

  if (op_del->isDefined())
    return op_del->getNumParams() == unsized_params || sized ? op_del : nullptr;

  // Only the sized form forwards to a replacement the program did define.
  if (!sized)
    return nullptr;

  for (const clang::NamedDecl *d :
       op_del->getDeclContext()->lookup(op_del->getDeclName()))
    if (
      const auto *fd = llvm::dyn_cast<clang::FunctionDecl>(d);
      fd && (fd->getNumParams() == unsized_params &&
             is_aligned_deallocation(*fd) == aligned && fd->isDefined()))
      return fd;

  return nullptr;
}

// Does this new-expression initializer value-initialise the allocated elements?
// Clang spells the same request three ways: an ImplicitValueInitExpr for a
// scalar element, an InitListExpr with no explicit initialiser for the braced
// form, and, for a class element, a CXXConstructExpr carrying the zeroing flag
// (set exactly when the constructor is not user-provided, so the elements are
// zero-initialised before it runs).
static bool zero_initialises(const clang::Expr &init)
{
  if (llvm::isa<clang::ImplicitValueInitExpr>(init))
    return true;

  if (const auto *ile = llvm::dyn_cast<clang::InitListExpr>(&init))
  {
    // A list with explicit initialisers zero-fills only the tail; modelling
    // that needs the leading values too, which this does not supply.
    if (ile->getNumInits() != 0)
      return false;

    // For an array new the per-element request is the filler, not an init, so
    // a filler running a user-provided constructor must not be zeroed on top.
    if (const clang::Expr *filler = ile->getArrayFiller())
      return zero_initialises(*filler);

    return true;
  }

  if (const auto *ce = llvm::dyn_cast<clang::CXXConstructExpr>(&init))
    return ce->requiresZeroInitialization();

  return false;
}

/// A trivial destructor does nothing; a delete of such a type runs none.
static bool runs_destructor(const clang::QualType &type)
{
  const clang::CXXRecordDecl *rec = type->getAsCXXRecordDecl();
  return rec && !rec->hasTrivialDestructor();
}

/// Attach a new-expression's initializer, and for an array its braced list's
/// filler: a run-time element count can reach past the list.
bool clang_cpp_convertert::get_new_initializer(
  const clang::CXXNewExpr &ne,
  exprt &new_expr)
{
  // A trivial default constructor does nothing, and for `new T[n]` running it
  // per element is a loop symbolic n leaves unbounded.
  const auto *trivial_ctor =
    llvm::dyn_cast<clang::CXXConstructExpr>(ne.getInitializer());
  if (
    ne.isArray() && trivial_ctor &&
    trivial_ctor->getConstructor()->isTrivial() &&
    !new_expr.get_bool("zero_initialized"))
    return false;

  exprt init;
  if (get_expr(*ne.getInitializer(), init))
    return true;
  convert_expression_to_code(init);
  new_expr.initializer(init);

  const auto *list = llvm::dyn_cast<clang::InitListExpr>(ne.getInitializer());
  if (!ne.isArray() || list == nullptr)
    return false;

  exprt filler;
  if (get_array_filler(*list, filler))
    return true;
  if (filler.is_not_nil())
    new_expr.add("array_filler") = filler;
  return false;
}

/// The id a catch handler matches a throw on. The catch type rides on the
/// handler block's own type and is read off it exactly once -- here.
/// clang_cpp_adjust used to do it, which is too late for an IREP2 adjust pass:
/// code_block2t has no type to carry it across the seam
/// (docs/roadmap/scope-clang-cpp-irep2.md §3.13).
static void set_handler_exception_id(const namespacet &ns, exprt &handler)
{
  std::vector<irep_idt> ids;
  convert_exception_id(ns, handler.type(), "", ids);
  if (!ids.empty())
    handler.set("exception_id", ids.front());
}

/// The object a typeid expression refers to, which has static storage duration
/// ([expr.typeid]/1): one per type name. A polymorphic operand's dynamic type
/// is only known when it is evaluated, so its site gets its own object,
/// assigned there.
exprt clang_cpp_convertert::typeid_object(
  const exprt &value,
  const std::string &type_name,
  const clang::Stmt &stmt,
  bool dynamic)
{
  std::string id = "c:@__ESBMC_typeid@" + type_name;
  if (dynamic)
  {
    locationt l;
    get_start_location_from_stmt(stmt, l);
    id += "@" + l.file().as_string() + ":" + l.line().as_string() + ":" +
          l.column().as_string();
  }

  const symbolt *s = context.find_symbol(id);
  if (!s)
  {
    symbolt symbol;
    get_default_symbol(symbol, "", value.type(), id, id, locationt());
    symbol.lvalue = true;
    symbol.static_lifetime = true;
    symbol.set_value(
      dynamic ? gen_zero(get_complete_type(value.type(), ns), true) : value);
    s = context.move_symbol_to_context(symbol);
  }

  exprt object = symbol_expr(*s);
  if (!dynamic)
    return object;

  side_effect_exprt assign("assign", object.type());
  assign.copy_to_operands(object, value);
  exprt comma("comma", object.type());
  comma.copy_to_operands(assign, object);
  return comma;
}

/// A pseudo-destructor call does nothing but evaluate its base
/// ([expr.pseudo]/1) -- there is nothing to call. Reduce it where it is built,
/// so the node never reaches the goto program: IREP2 has no kind for it, and an
/// adjust pass that migrates first therefore cannot see it at all
/// (docs/roadmap/scope-clang-cpp-irep2.md §3.15). Applied at get_expr's exit so
/// it covers every call spelling. No adjust pass handles the node.
static void reduce_pseudo_destructor_call(exprt &expr)
{
  // The legacy arm only ever saw a side_effect_expr_function_callt. Say so,
  // rather than leaning on "two operands whose first carries this id" -- true
  // of nothing else today, but it states no precondition.
  if (
    expr.id() != "sideeffect" || expr.operands().size() != 2 ||
    expr.op0().id() != "cpp-pseudo-destructor")
    return;

  assert(expr.op0().operands().size() == 1);
  expr = expr.op0().op0();
}

/// Whether a thrown type's exception ids follow from the type alone, *and*
/// cannot change between here and the adjust pass.
///
/// A class type's id is its symbol's name and its bases come from the symbol
/// table, a lookup this early in conversion cannot rely on; everything else
/// resolves to the `#cpp_type` spelling, which the IREP2 seam does not carry,
/// so those ids are recorded at conversion time instead (§7.6). Pointer layers
/// are stripped because convert_exception_id recurses through them.
///
/// An **array** operand is excluded: it decays between here and the legacy
/// pass, so an id recorded from the pre-decay type is not the one the handler
/// is matched against. A pointer is fine and is recursed through, as
/// convert_exception_id does.
static bool exception_id_needs_no_lookup(const typet &type)
{
  if (type.id() == "array")
    return false;

  if (type.id() == "pointer")
    return exception_id_needs_no_lookup(type.subtype());

  return type.id() != "symbol" && type.id() != "struct" &&
         !type.cpp_type().empty();
}

/// Record a throw's exception ids at conversion time, for the operand types
/// whose ids follow from the type alone.
///
/// A primitive's id is its `#cpp_type` spelling, and the IREP2 seam does not
/// carry that: computed from a back-migrated type, `throw 1` reads as
/// `signedbv` while the handler, whose ids never cross the seam, still reads
/// `signed_int`, and the throw escapes uncaught. A class type is left to the
/// adjust pass instead: its id is the type symbol's name, which crosses
/// intact, and resolving its bases needs a lookup this early in conversion
/// (docs/roadmap/scope-clang-cpp-irep2.md §7.6).
static void
record_primitive_exception_ids(exprt &throw_expr, const namespacet &ns)
{
  if (!exception_id_needs_no_lookup(throw_expr.op0().type()))
    return;

  std::vector<irep_idt> ids;
  convert_exception_id(ns, throw_expr.op0().type(), "", ids);

  irept exception_list("exception_list");
  exception_list.get_sub().resize(ids.size());
  for (std::size_t i = 0; i < ids.size(); i++)
    exception_list.get_sub()[i].id(ids[i]);
  throw_expr.set("exception_list", exception_list);
}

/// The type of std::type_info's second field, __impl (a `const void *`).
/// pointer_type() is an integer type, which gives the struct a field of the
/// wrong sort under Z3 (#13438).
static typet type_info_impl_type(const namespacet &ns, const typet &t)
{
  const typet &followed = ns.follow(t);
  if (followed.is_struct() && to_struct_type(followed).components().size() > 1)
    return to_struct_type(followed).components()[1].type();
  return pointer_typet(empty_typet());
}

/// C++23 extends every temporary of a range-for's initializer to the end of
/// the loop (P2718R0, [class.temporary]), not only the one the range
/// reference binds to: mark the range declaration so goto_convert keeps them.
static void mark_range_declaration(exprt &decl)
{
  if (config.language.cpp_std >= cxx_stdt::cpp23)
    decl.location().set("#extends_all_temporaries", true);
}

// The converter leaves the decay of a function or array to the adjuster. That
// is too late for a temporary, whose type must already be the pointer's.
static void
decay_if_pointer(const namespacet &ns, const clang::QualType &t, exprt &expr)
{
  if (!t->isPointerType())
    return;
  if (expr.type().is_code())
    expr = address_of_exprt(expr);
  else if (expr.type().is_array())
    gen_typecast(ns, expr, pointer_typet(expr.type().subtype()));
}

bool clang_cpp_convertert::get_expr(const clang::Stmt &stmt, exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(stmt, location);

  switch (stmt.getStmtClass())
  {
  case clang::Stmt::CXXReinterpretCastExprClass:
  // TODO: ReinterpretCast should actually generate a bitcast
  case clang::Stmt::CXXFunctionalCastExprClass:
  case clang::Stmt::CXXStaticCastExprClass:
  case clang::Stmt::CXXConstCastExprClass:
  {
    const clang::CastExpr &cast = static_cast<const clang::CastExpr &>(stmt);

    if (get_cast_expr(cast, new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXDefaultArgExprClass:
  {
    const clang::CXXDefaultArgExpr &cxxdarg =
      static_cast<const clang::CXXDefaultArgExpr &>(stmt);

    llvm::SaveAndRestore<const clang::Expr *> use(
      default_use, enter_default(cxxdarg));
    if (get_expr(*cxxdarg.getExpr(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXDefaultInitExprClass:
  {
    const clang::CXXDefaultInitExpr &cxxdie =
      static_cast<const clang::CXXDefaultInitExpr &>(stmt);

    llvm::SaveAndRestore<const clang::Expr *> use(
      default_use, enter_default(cxxdie));
    default_init_function.push_back(current_functionDecl);
    const bool failed =
      get_expr(elided_copy_source(*cxxdie.getExpr()), new_expr);
    default_init_function.pop_back();
    if (failed)
      return true;

    break;
  }

  case clang::Stmt::InitListExprClass:
  case clang::Stmt::CXXParenListInitExprClass:
    if (clang_c_convertert::get_expr(stmt, new_expr))
      return true;
    if (
      initialize_members_in_order(
        static_cast<const clang::Expr &>(stmt), new_expr))
      return true;
    break;

  case clang::Stmt::CXXDynamicCastExprClass:
  {
    const clang::CXXDynamicCastExpr &cast =
      static_cast<const clang::CXXDynamicCastExpr &>(stmt);

    if (cast.isAlwaysNull())
    {
      typet t;
      if (get_type(cast.getType(), t))
        return true;

      new_expr = gen_zero(gen_pointer_type(t));
    }
    // Route every other dynamic_cast through build_dynamic_cast rather
    // than get_cast_expr — get_cast_expr now rejects CK_Dynamic since the
    // C frontend cannot perform the runtime check the cast requires.
    else if (build_dynamic_cast(cast, new_expr))
      return true;

    break;
  }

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

  case clang::Stmt::ConceptSpecializationExprClass:
  {
    const clang::ConceptSpecializationExpr &concept_expr =
      static_cast<const clang::ConceptSpecializationExpr &>(stmt);

    new_expr = gen_boolean(concept_expr.isSatisfied());
    break;
  }

  // If this node is the template (not a specialization), then
  // isSatisfied asserts an error.
  case clang::Stmt::RequiresExprClass:
  {
    const auto &requires_expr = static_cast<const clang::RequiresExpr &>(stmt);

    new_expr = gen_boolean(requires_expr.isSatisfied());
    break;
  }

  case clang::Stmt::CXXMemberCallExprClass:
  {
    const clang::CXXMemberCallExpr &member_call =
      static_cast<const clang::CXXMemberCallExpr &>(stmt);

    const clang::Stmt *callee = member_call.getCallee();

    exprt callee_expr;
    if (get_expr(*callee, callee_expr))
      return true;

    typet type;
    clang::QualType qtype = member_call.getCallReturnType(*ASTContext);
    if (get_type(qtype, type))
      return true;

    side_effect_expr_function_callt call;
    call.function() = callee_expr;
    call.type() = type;

    // Add implicit object call: a this pointer or an object
    exprt implicit_object;
    if (get_expr(*member_call.getImplicitObjectArgument(), implicit_object))
      return true;

    call.arguments().push_back(implicit_object);

    // Do args
    for (const clang::Expr *arg : member_call.arguments())
    {
      exprt single_arg;
      if (get_expr(elided_copy_source(*arg), single_arg))
        return true;

      call.arguments().push_back(single_arg);
    }

    new_expr = std::move(call);
    break;
  }

  // C++20 rewritten comparisons: when only operator<=> (or operator==) is
  // declared, clang synthesises operator</>/<=/>= from it and wraps the
  // synthesised call as a CXXRewrittenBinaryOperator. The semantic form
  // is the actual rewrite (e.g. `(a <=> b) < 0`); forward to it.
  case clang::Stmt::CXXRewrittenBinaryOperatorClass:
  {
    const clang::CXXRewrittenBinaryOperator &rb =
      static_cast<const clang::CXXRewrittenBinaryOperator &>(stmt);
    if (get_expr(*rb.getSemanticForm(), new_expr))
      return true;
    break;
  }

  case clang::Stmt::CXXOperatorCallExprClass:
  {
    const clang::CXXOperatorCallExpr &operator_call =
      static_cast<const clang::CXXOperatorCallExpr &>(stmt);

    const clang::Stmt *callee = operator_call.getCallee();

    exprt callee_expr;
    if (get_expr(*callee, callee_expr))
      return true;

    typet type;
    clang::QualType qtype = operator_call.getCallReturnType(*ASTContext);
    if (get_type(qtype, type))
      return true;

    side_effect_expr_function_callt call;
    call.function() = callee_expr;
    call.type() = type;

    // C++23 allows a static operator(): `static int operator()(int);`. Clang
    // still puts the object expression as arg 0 of the CXXOperatorCallExpr,
    // but a static method has no implicit-object parameter, so passing the
    // object would clash with the function's actual signature. Skip it.
    auto args = operator_call.arguments();
    auto begin = args.begin();
    const auto *direct = operator_call.getDirectCallee();
    if (
      const auto *md = llvm::dyn_cast_or_null<clang::CXXMethodDecl>(direct);
      md && md->isStatic())
    {
      assert(begin != args.end());
      ++begin;
    }

    for (auto it = begin; it != args.end(); ++it)
    {
      exprt single_arg;
      if (get_expr(elided_copy_source(**it), single_arg))
        return true;

      call.arguments().push_back(single_arg);
    }

    new_expr = std::move(call);
    break;
  }

  case clang::Stmt::CXXBindTemporaryExprClass:
  {
    const clang::CXXBindTemporaryExpr &cxxbtmp =
      static_cast<const clang::CXXBindTemporaryExpr &>(stmt);

    if (get_expr(*cxxbtmp.getSubExpr(), new_expr))
      return true;

    make_temporary(new_expr);

    break;
  }

  case clang::Stmt::SubstNonTypeTemplateParmExprClass:
  {
    const clang::SubstNonTypeTemplateParmExpr &substnttp =
      static_cast<const clang::SubstNonTypeTemplateParmExpr &>(stmt);

    if (get_expr(*substnttp.getReplacement(), new_expr))
      return true;

    break;
  }

  case clang::Stmt::MaterializeTemporaryExprClass:
  {
    const clang::MaterializeTemporaryExpr &mtemp =
      static_cast<const clang::MaterializeTemporaryExpr &>(stmt);

    exprt tmp;
    if (get_expr(*mtemp.getSubExpr(), tmp))
      return true;

    // If the sub-expression already materialised a temporary (e.g. a class
    // prvalue `B(7)`, lowered to a temporary_object by the constructor call),
    // bind the reference directly to it. Wrapping it in a second
    // temporary_object would construct one object and then copy it into
    // another, leaving both with a scope-exit destructor.
    exprt addr;
    if (tmp.id() == "sideeffect" && tmp.statement() == "temporary_object")
      addr = address_of_exprt(tmp);
    else
    {
      decay_if_pointer(ns, mtemp.getType(), tmp);
      side_effect_exprt temporary("temporary_object");
      temporary.type() = tmp.type();
      temporary.copy_to_operands(tmp);
      addr = address_of_exprt(temporary);
    }

    if (mtemp.isBoundToLvalueReference())
      addr.type().set("#reference", true);
    else
      addr.type().set("#rvalue_reference", true);

    new_expr.swap(addr);

    break;
  }

  case clang::Stmt::CXXNewExprClass:
  {
    const clang::CXXNewExpr &ne = static_cast<const clang::CXXNewExpr &>(stmt);

    typet t;
    if (get_type(ne.getType(), t))
      return true;

    // Placement new ([expr.new]/11): only the reserved non-allocating
    // ::operator new(size_t, void*) qualifies — a user-declared
    // pointer-parameter operator new or std::nothrow keeps the allocating
    // path below.
    if (
      !ne.isArray() && ne.getOperatorNew() &&
      ne.getOperatorNew()->isReservedGlobalPlacementOperator())
    {
      if (get_placement_new(ne, t, location, new_expr))
        return true;
      break;
    }

    if (ne.isArray())
    {
      new_expr = side_effect_exprt("cpp_new[]", t);

      // TODO: Implement support when the array size is empty
      assert(ne.getArraySize());
      exprt size;
      if (get_expr(**ne.getArraySize(), size))
        return true;

      new_expr.size(size);
    }
    else
    {
      new_expr = side_effect_exprt("cpp_new", t);
    }

    if (get_new_storage(ne, new_expr))
      return true;

    // [expr.new]/24: `new T[n]()` and `new T[n]{}` value-initialise every
    // element, which zero-initialises whatever the element constructor -- if
    // there is one at all -- does not write itself. Plain `new T[n]`
    // default-initialises and correctly leaves a scalar element indeterminate,
    // so the two forms must be told apart here (github #6588).
    if (
      ne.isArray() && ne.hasInitializer() &&
      zero_initialises(*ne.getInitializer()))
      new_expr.set("zero_initialized", true);

    if (ne.hasInitializer() && get_new_initializer(ne, new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXDeleteExprClass:
  {
    const clang::CXXDeleteExpr &de =
      static_cast<const clang::CXXDeleteExpr &>(stmt);

    new_expr = de.isArrayFormAsWritten()
                 ? side_effect_exprt("cpp_delete[]", empty_typet())
                 : side_effect_exprt("cpp_delete", empty_typet());

    exprt arg;
    if (get_expr(*de.getArgument(), arg))
      return true;

    new_expr.move_to_operands(arg);

    if (get_dealloc_function(de, new_expr))
      return true;

    // `delete[]` of a `T (*)[m]` destroys T elements ([expr.delete]/6).
    const clang::QualType destroyed =
      ASTContext->getBaseElementType(de.getDestroyedType());
    if (runs_destructor(destroyed))
    {
      typet destt;
      if (get_type(destroyed, destt))
        return true;
      new_expr.type() = std::move(destt);
    }

    break;
  }

  case clang::Stmt::ConditionalOperatorClass:
  {
    const clang::ConditionalOperator &ternary =
      static_cast<const clang::ConditionalOperator &>(stmt);

    // C++ [expr.cond]/2: a throw-expression operand contributes no value, so
    // the branch has to become a statement rather than something the
    // conditional's result is built from. Materialising a class-typed
    // conditional takes the address of each branch, which for the throw is
    // meaningless and used to abort inside the solver with an irep dump
    // (issue #6717). Scalar conditionals never materialise, so they are
    // unaffected and keep working.
    if (
      ternary.getType()->isRecordType() &&
      (llvm::isa<clang::CXXThrowExpr>(
         ternary.getTrueExpr()->IgnoreParenImpCasts()) ||
       llvm::isa<clang::CXXThrowExpr>(
         ternary.getFalseExpr()->IgnoreParenImpCasts())))
    {
      log_error(
        "ESBMC currently does not support a throw-expression in a "
        "class-typed conditional");
      return true;
    }

    bool elided = false;
    if (get_conditional_class_prvalue(ternary, new_expr, elided))
      return true;
    if (!elided && clang_c_convertert::get_expr(stmt, new_expr))
      return true;

    // An lvalue conditional denotes an object, not a copy of one. The C path
    // types the `if` from getType(), which drops the reference, so both
    // branches were dereferenced into a temporary and an assignment through
    // the conditional left the original untouched (issue #6717).
    if (
      !elided && ternary.isLValue() && new_expr.id() == "if" &&
      new_expr.operands().size() == 3 &&
      (is_reference(new_expr.op1().type()) ||
       is_reference(new_expr.op2().type())))
    {
      typet ref = reference_typet();
      ref.subtype() = new_expr.type();
      new_expr.type() = std::move(ref);
    }
    break;
  }

  case clang::Stmt::CXXPseudoDestructorExprClass:
  {
    const clang::CXXPseudoDestructorExpr &cxxpd =
      static_cast<const clang::CXXPseudoDestructorExpr &>(stmt);
    // A pseudo-destructor expression has no run-time semantics beyond
    // evaluating the base expression.
    exprt base;
    if (get_expr(*cxxpd.getBase(), base))
      return true;
    new_expr = exprt("cpp-pseudo-destructor");
    new_expr.move_to_operands(base);
    break;
  }

  case clang::Stmt::CXXScalarValueInitExprClass:
  {
    const clang::CXXScalarValueInitExpr &cxxsvi =
      static_cast<const clang::CXXScalarValueInitExpr &>(stmt);

    typet t;
    if (get_type(cxxsvi.getType(), t))
      return true;

    new_expr = gen_zero(t);
    break;
  }

  case clang::Stmt::CXXConstructExprClass:
  {
    const clang::CXXConstructExpr &cxxc =
      static_cast<const clang::CXXConstructExpr &>(stmt);

    if (get_constructor_call(cxxc, new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXThisExprClass:
  {
    if (get_this(static_cast<const clang::CXXThisExpr &>(stmt), new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXTemporaryObjectExprClass:
  {
    const clang::CXXTemporaryObjectExpr &cxxtoe =
      static_cast<const clang::CXXTemporaryObjectExpr &>(stmt);

    // get the constructor call making this temporary
    if (get_constructor_call(cxxtoe, new_expr))
      return true;

    break;
  }

  case clang::Stmt::CXXInheritedCtorInitExprClass:
  {
    // Synthesised inside a constructor introduced by `using Base::Base;`.
    // Lower it to a base-ctor call that forwards the enclosing inheriting
    // constructor's parameters.
    const clang::CXXInheritedCtorInitExpr &ice =
      static_cast<const clang::CXXInheritedCtorInitExpr &>(stmt);

    // Virtual bases follow a different lowering: only the most-derived
    // object constructs them, so naively forwarding here can double-init.
    // Reject rather than silently miscompile.
    if (ice.constructsVBase())
    {
      log_error(
        "Inherited constructor for virtual base is not supported yet "
        "(see #4271)");
      return true;
    }

    if (!new_expr.base_ctor_derived())
    {
      log_error(
        "CXXInheritedCtorInitExpr encountered outside a base-class "
        "initializer context");
      return true;
    }

    exprt callee_decl;
    if (get_decl_ref(*ice.getConstructor(), callee_decl))
      return true;

    typet type;
    if (get_type(ice.getType(), type))
      return true;

    side_effect_expr_function_callt call;
    call.function() = callee_decl;
    call.type() = type;

    gen_typecast_base_ctor_call(callee_decl, call, new_expr);

    // Forward the enclosing inheriting constructor's parameters.
    assert(current_functionDecl);
    for (const clang::ParmVarDecl *p : current_functionDecl->parameters())
    {
      exprt arg;
      if (get_decl_ref(*p, arg))
        return true;
      call.arguments().push_back(arg);
    }

    // Inherited constructors are lowered as base-object constructor calls, so
    // the complete-object virtual-base initialisation must be suppressed.
    if (ice.getConstructor()->getParent()->getNumVBases() > 0)
      call.arguments().push_back(gen_boolean(false));

    call.set("constructor", 1);
    new_expr.swap(call);
    break;
  }

  case clang::Stmt::SizeOfPackExprClass:
  {
    const clang::SizeOfPackExpr &size_of_pack =
      static_cast<const clang::SizeOfPackExpr &>(stmt);
    if (size_of_pack.isValueDependent())
    {
      std::ostringstream oss;
      llvm::raw_os_ostream ross(oss);
      enable_ast_dump_colors(ross, *ASTContext);
      ross << "Conversion of unsupported value-dependent size-of-pack expr: \"";
      ross << stmt.getStmtClassName() << "\" to expression"
           << "\n";
      stmt.dump(ross, *ASTContext);
      ross.flush();
      log_error("{}", oss.str());
      return true;
    }
    else
    {
      new_expr = constant_exprt(
        integer2binary(size_of_pack.getPackLength(), bv_width(size_type())),
        integer2string(size_of_pack.getPackLength()),
        size_type());
    }
    break;
  }

  case clang::Stmt::CXXTryStmtClass:
  {
    const clang::CXXTryStmt &cxxtry =
      static_cast<const clang::CXXTryStmt &>(stmt);

    new_expr = codet("cpp-catch");

    exprt try_body;
    if (get_expr(*cxxtry.getTryBlock(), try_body))
      return true;

    new_expr.location() = try_body.location();
    new_expr.move_to_operands(try_body);

    for (unsigned i = 0; i < cxxtry.getNumHandlers(); i++)
    {
      exprt handler;
      if (get_expr(*cxxtry.getHandler(i), handler))
        return true;

      set_handler_exception_id(namespacet(context), handler);
      new_expr.move_to_operands(handler);
    }

    break;
  }

  case clang::Stmt::CXXCatchStmtClass:
  {
    const clang::CXXCatchStmt &cxxcatch =
      static_cast<const clang::CXXCatchStmt &>(stmt);

    if (get_expr(*cxxcatch.getHandlerBlock(), new_expr))
      return true;

    exprt decl;
    if (cxxcatch.getExceptionDecl())
    {
      if (get_decl(*cxxcatch.getExceptionDecl(), decl))
        return true;

      if (get_type(*cxxcatch.getCaughtType(), new_expr.type()))
        return true;
    }
    else
    {
      // for catch(...), we don't need decl
      decl = code_skipt();
      new_expr.type().set("ellipsis", 1);
    }

    convert_expression_to_code(decl);
    codet::operandst &ops = new_expr.operands();
    ops.insert(ops.begin(), decl);

    break;
  }

  case clang::Stmt::CXXThrowExprClass:
  {
    const clang::CXXThrowExpr &cxxte =
      static_cast<const clang::CXXThrowExpr &>(stmt);

    new_expr = side_effect_exprt("cpp-throw", empty_typet());

    exprt tmp;
    if (cxxte.getSubExpr())
    {
      if (get_expr(elided_copy_source(*cxxte.getSubExpr()), tmp))
        return true;

      new_expr.move_to_operands(tmp);
      // Deliberately the moved-from `tmp`, i.e. empty: a cpp-throw's own type
      // is set by the adjust pass, and giving it the operand's type here
      // changes the default path (three try_catch rows stop failing as they
      // should).
      new_expr.type() = tmp.type();

      record_primitive_exception_ids(new_expr, namespacet(context));
    }

    break;
  }

  case clang::Stmt::CXXTypeidExprClass:
  {
    const clang::CXXTypeidExpr &cxxtid =
      static_cast<const clang::CXXTypeidExpr &>(stmt);

    std::string type_name;
    // For a polymorphic glvalue operand, [expr.typeid]/2 requires the operand
    // to be evaluated: the answer is the *dynamic* type, which is only
    // reachable through the object's vtable. `vtable_read` holds that read when
    // applicable; it also faults on a null `*p`, as std::bad_typeid mandates.
    exprt vtable_read = nil_exprt();
    // Name of the vtable component holding the dynamic type's printed name,
    // empty unless the operand is a polymorphic glvalue.
    irep_idt dynamic_name_comp;
    if (cxxtid.isTypeOperand())
    {
      const clang::QualType qtype = cxxtid.getTypeOperand(*ASTContext);
      type_name = rtti_type_name(qtype);
    }
    else
    {
      const clang::QualType qtype = cxxtid.getExprOperand()->getType();
      type_name = rtti_type_name(qtype);

      const clang::CXXRecordDecl *rd = qtype->getAsCXXRecordDecl();
      if (!cxxtid.isMostDerived(*ASTContext) && rd && rd->isPolymorphic())
      {
        exprt operand;
        if (get_expr(*cxxtid.getExprOperand(), operand))
          return true;

        const typet &op_type = ns.follow(operand.type());
        if (op_type.is_struct())
          for (const auto &comp : to_struct_type(op_type).components())
            if (comp.get_bool("is_vtptr"))
            {
              vtable_read = member_exprt(operand, comp.name(), comp.type());
              dynamic_name_comp = rtti_name_component_id(
                to_pointer_type(comp.type()).subtype().identifier());
              break;
            }
      }
    }

    // Size the array as type_name.size() + 1 so the stored string keeps its
    // terminating '\0'; type_info::name() returns this pointer, and reading it
    // as a C string (e.g. strlen) would otherwise run off the end (#6308).
    string_constantt string_name(type_name);

    typet t;
    if (get_type(cxxtid.getType(), t))
      return true;

    // In the front-end implementation, constant struct is constructed and
    // assigned to the temporary object
    // tmp = { .__name=&"int"[0], .std::type_info@vtable_pointer=0 }
    // const std::type_info& = &tmp
    // type_info identity is the __name pointer, so for a polymorphic glvalue
    // __name is taken from the vtable the object actually points at rather than
    // from the operand's static type -- that is what makes the result reflect
    // the dynamic type (#6310).
    exprt name = address_of_exprt(string_name);
    if (!dynamic_name_comp.empty())
    {
      name = member_exprt(
        dereference_exprt(vtable_read, vtable_read.type()),
        dynamic_name_comp,
        pointer_typet(char_type()));
    }

    const typet impl_type = type_info_impl_type(ns, t);
    exprt sym("struct", t);
    sym.copy_to_operands(name);
    if (vtable_read.is_not_nil())
    {
      // Reading the vtable pointer dereferences the operand, so a null operand
      // faults here (modelling std::bad_typeid). Cast to the field type.
      gen_typecast(ns, vtable_read, impl_type);
      sym.copy_to_operands(vtable_read);
    }
    else
      sym.copy_to_operands(gen_zero(impl_type));

    new_expr = typeid_object(sym, type_name, stmt, vtable_read.is_not_nil());
    break;
  }
  case clang::Stmt::LambdaExprClass:
  {
    const clang::LambdaExpr &lambda_expr =
      static_cast<const clang::LambdaExpr &>(stmt);

    // Construct a new object of the lambda class
    typet lambda_class_type;

    clang::CXXRecordDecl *lambda_class = lambda_expr.getLambdaClass();
#if CLANG_VERSION_MAJOR >= 22
    const clang::Type *lambda_type = lambda_class->getASTContext()
                                       .getCanonicalTagType(lambda_class)
                                       .getTypePtr();
#else
    const clang::Type *lambda_type = lambda_class->getTypeForDecl();
#endif
    if (
      get_struct_union_class(*lambda_class) ||
      get_type(*lambda_type, lambda_class_type))
      return true;

    exprt sym("struct", lambda_class_type);
    // both `captures` (via `capture_begin`) and `capture_inits` have hopefully
    // the same size and order
    const auto *capture = lambda_expr.capture_begin();
    for (const auto &it : lambda_expr.capture_inits())
    {
      assert(capture != lambda_expr.capture_end());
      exprt init;
      if (get_expr(*it, init))
        return true;

      if (capture->getCaptureKind() == clang::LambdaCaptureKind::LCK_ByRef)
      {
        // If the capture is by reference, we need to pass the address
        init = address_of_exprt(init);
        // (`this` can also be captured by ref, but it's already a pointer)
      }
      sym.move_to_operands(init);
      capture++;
    }
    new_expr = std::move(sym);

    break;
  }
  case clang::Stmt::CXXStdInitializerListExprClass:
  {
    const clang::CXXStdInitializerListExpr &cxxstdinit =
      static_cast<const clang::CXXStdInitializerListExpr &>(stmt);

    exprt list;
    if (get_expr(*cxxstdinit.getSubExpr(), list))
      return true;

    exprt size = static_cast<const exprt &>(list.type().subtype().size_irep());

    typet t;
    if (get_type(*cxxstdinit.getType(), t))
      return true;

    const struct_union_typet &this_type = to_struct_union_type(ns.follow(t));
    exprt sym("struct", this_type);

    // { ._M_array=&list[0], ._M_len=size }
    sym.move_to_operands(list);
    sym.move_to_operands(size);

    // Implicit construction of a std::initializer_list<T> objectcal
    // from an array temporary within list-initialization
    // Therefore the AST does not call the constructor
    new_expr = std::move(sym);

    break;
  }

  case clang::Stmt::CXXForRangeStmtClass:
  {
    const clang::CXXForRangeStmt &cxxfor =
      static_cast<const clang::CXXForRangeStmt &>(stmt);

    codet decls("decl-block");
    const clang::Stmt *init_stmt = cxxfor.getInit();
    if (init_stmt)
    {
      exprt init;
      if (get_expr(*init_stmt, init))
        return true;

      decls.move_to_operands(init.op0());
    }

    exprt cond;
    if (get_expr(*cxxfor.getCond(), cond))
      return true;

    codet inc = code_skipt();
    const clang::Stmt *inc_stmt = cxxfor.getInc();
    if (inc_stmt && get_expr(*inc_stmt, inc))
      return true;
    convert_expression_to_code(inc);

    exprt range;
    if (get_expr(*cxxfor.getRangeStmt(), range))
      return true;
    mark_range_declaration(range.op0());

    exprt begin;
    if (get_expr(*cxxfor.getBeginStmt(), begin))
      return true;

    exprt end;
    if (get_expr(*cxxfor.getEndStmt(), end))
      return true;

    // The corresponding decls are taken from
    // decl-blocks and integrated in the one decl-block
    decls.move_to_operands(range.op0(), begin.op0(), end.op0());
    convert_expression_to_code(decls);

    codet body = code_skipt();
    const clang::Stmt *body_stmt = cxxfor.getBody();
    if (body_stmt && get_expr(*body_stmt, body))
      return true;

    const clang::Stmt *loop_var = cxxfor.getLoopVarStmt();
    exprt loop;
    if (loop_var && get_expr(*loop_var, loop))
      return true;

    // When body is not a block (single-statement without braces), it is a raw
    // expression or non-block code node.
    convert_expression_to_code(body);
    body.make_block();
    codet::operandst &ops = body.operands();
    ops.insert(ops.begin(), loop);

    code_fort code_for;
    code_for.init() = std::move(decls);
    code_for.cond() = std::move(cond);
    code_for.iter() = std::move(inc);
    code_for.body() = std::move(body);

    new_expr = std::move(code_for);
    break;
  }

  case clang::Stmt::ArrayInitLoopExprClass:
    if (
      get_array_init_loop(
        static_cast<const clang::ArrayInitLoopExpr &>(stmt), new_expr))
      return true;
    break;

  case clang::Stmt::ArrayInitIndexExprClass:
  {
    typet t;
    if (
      get_type(
        static_cast<const clang::ArrayInitIndexExpr &>(stmt).getType(), t))
      return true;

    new_expr = from_integer(array_init_index, t);
    break;
  }

  case clang::Stmt::OpaqueValueExprClass:
  {
    auto source = array_init_sources.find(&stmt);
    if (source == array_init_sources.end())
      return clang_c_convertert::get_expr(stmt, new_expr);

    new_expr = source->second;
    break;
  }

  case clang::Stmt::CXXNoexceptExprClass:
  {
    const clang::CXXNoexceptExpr &noexcept_expr =
      static_cast<const clang::CXXNoexceptExpr &>(stmt);

    // A value-dependent noexcept(...) only appears in an un-instantiated
    // template body; Clang re-converts each instantiation, where getValue()
    // is well-defined. Conservatively assume "may throw" (false) so the
    // un-instantiated form is harmless.
    if (noexcept_expr.isValueDependent())
    {
      log_debug("c++", "value-dependent noexcept expr: assuming false");
      new_expr = false_exprt();
      break;
    }

    if (noexcept_expr.getValue())
      new_expr = true_exprt();
    else
      new_expr = false_exprt();
    break;
  }

  case clang::Stmt::UserDefinedLiteralClass:
  {
    const clang::UserDefinedLiteral &udl =
      static_cast<const clang::UserDefinedLiteral &>(stmt);

    exprt callee_expr;
    if (get_expr(*udl.getCallee(), callee_expr))
      return true;

    typet type;
    if (get_type(udl.getCallReturnType(*ASTContext), type))
      return true;

    side_effect_expr_function_callt call;
    call.function() = callee_expr;
    call.type() = type;

    for (const clang::Expr *arg : udl.arguments())
    {
      exprt single_arg;
      if (get_expr(*arg, single_arg))
        return true;

      call.arguments().push_back(single_arg);
    }

    new_expr = std::move(call);
    break;
  }

  default:
    if (clang_c_convertert::get_expr(stmt, new_expr))
      return true;
    break;
  }

  reduce_pseudo_destructor_call(new_expr);

  new_expr.location() = std::move(location);
  return false;
}

// A constructor needs the hidden `__is_complete` parameter iff its class has
// one or more virtual base subobjects (directly or transitively). getNumVBases
// returns the flattened set of virtual bases collected at this class, so it is
// nonzero for every class in a hierarchy that reaches a virtual base. See #938.
static bool ctor_needs_is_complete_param(const clang::CXXConstructorDecl &cxxcd)
{
  return cxxcd.getParent()->getNumVBases() > 0;
}

bool clang_cpp_convertert::get_constructor_call(
  const clang::CXXConstructExpr &constructor_call,
  exprt &new_expr)
{
  // Get constructor call
  exprt callee_decl;
  if (get_decl_ref(*constructor_call.getConstructor(), callee_decl))
    return true;

  // Get type
  typet type;
  if (get_type(constructor_call.getType(), type))
    return true;

  // `T()` and `new T()` of a class whose default constructor is trivial
  // zero-initialise the object ([dcl.init]/8). Such a constructor has no body
  // to call, so the object would be left nondeterministic (#11171).
  if (
    constructor_call.requiresZeroInitialization() &&
    constructor_call.getConstructor()->isTrivial() &&
    constructor_call.getConstructor()->isDefaultConstructor() &&
    !new_expr.base_ctor_derived() && !new_expr.get_bool("#member_init") &&
    !new_expr.get_bool("#delegating_ctor"))
  {
    new_expr = gen_zero(get_complete_type(type, ns));
    return false;
  }

  side_effect_expr_function_callt call;
  call.function() = callee_decl;
  call.type() = type;

  /* TODO: Investigate when it's possible to avoid the temporary object:

  // Try to get the object that this constructor is constructing
  auto parents = ASTContext->getParents(constructor_call);
  auto it = parents.begin();
  const clang::Decl *objectDecl = it->get<clang::Decl>();
  if (!objectDecl && need_new_object(it->get<clang::Stmt>(), constructor_call))
    [...]

   */

  // Calling base constructor from derived constructor
  bool need_new_obj = false;

  if (new_expr.base_ctor_derived())
    gen_typecast_base_ctor_call(callee_decl, call, new_expr);
  else if (new_expr.get_bool("#member_init"))
  {
    /*
    struct A {A(int _a){}}; struct B {A a; B(int _a) : a(_a) {}};
    In this case, use members to construct the object directly
    */
  }
  else if (new_expr.get_bool("#delegating_ctor"))
  {
    // get symbol for this
    symbolt *s = context.find_symbol(new_expr.get("#delegating_ctor_this"));
    const symbolt &this_symbol = *s;
    assert(s);
    exprt implicit_this_symb = symbol_expr(this_symbol);

    call.arguments().push_back(implicit_this_symb);
  }
  else
  {
    exprt this_object = exprt("new_object");
    this_object.type() = type;

    /* first parameter is address to the object to be constructed */
    address_of_exprt tmp_expr(this_object);
    call.arguments().push_back(tmp_expr);

    need_new_obj = true;
  }

  // Do args
  for (const clang::Expr *arg : constructor_call.arguments())
  {
    exprt single_arg;
    if (get_expr(elided_copy_source(*arg), single_arg))
      return true;

    call.arguments().push_back(single_arg);
  }

  // Append the hidden `__is_complete` flag for constructors of classes with
  // virtual bases: a base-class constructor call (base_ctor_derived) is a
  // base-object construction and must not initialise the shared virtual base,
  // whereas any other construction site is the most-derived/complete object.
  // A delegating call forwards the enclosing ctor's completeness verbatim.
  if (ctor_needs_is_complete_param(*constructor_call.getConstructor()))
  {
    if (new_expr.get_bool("#delegating_ctor"))
    {
      symbolt *ic =
        context.find_symbol(new_expr.get("#delegating_ctor_is_complete"));
      assert(ic);
      call.arguments().push_back(symbol_expr(*ic));
    }
    else
      call.arguments().push_back(gen_boolean(!new_expr.base_ctor_derived()));
  }

  call.set("constructor", 1);

  if (need_new_obj)
    make_temporary(call);

  new_expr.swap(call);

  return false;
}

void clang_cpp_convertert::build_member_from_component(
  const clang::FunctionDecl &fd,
  exprt &component)
{
  // Add this pointer as first argument
  std::size_t address = reinterpret_cast<std::size_t>(fd.getFirstDecl());

  this_mapt::iterator it = this_map.find(address);
  if (!this_map.contains(address))
  {
    log_error(
      "Pointer `this' for method {} was not added to scope",
      clang_c_convertert::get_decl_name(fd));
    abort();
  }

  member_exprt member(
    symbol_exprt(it->second.first, it->second.second),
    component.name(),
    component.type());

  component.swap(member);
}

// A non-primary base subobject sits away from the start of the derived object
// (multiple inheritance); `this` must be adjusted to that subobject before the
// base is assigned or its destructor runs, otherwise ~Base reads the derived's
// leading storage (github #6021). Prefer the structural address
// `&this->@base@B`; a hierarchy that kept the legacy flattened layout has no
// such component, so mark the pointer for
// clang_c_adjust::adjust_derived_to_base instead. Both derive the displacement
// from ESBMC's own layout, which is what the base ctor `this` and the
// derived->base cast use -- clang's ABI offset disagrees with it once a virtual
// base is involved, and mixing the two put ~Base and Base on different bytes
// (#1866, #3894, #7025).
exprt clang_cpp_convertert::base_this(
  const clang::CXXRecordDecl &base,
  const exprt &deref,
  const irep_idt &this_id,
  const typet &this_ptr_type)
{
  std::string base_name;
  std::string base_id;
  get_decl_name(base, base_name, base_id);
  const irep_idt comp = base_subobject_name(base_id);
  const typet derived_struct = ns.follow(this_ptr_type.subtype());
  const symbolt *base_sym = context.find_symbol(base_id);
  if (!base_sym)
    return symbol_exprt(this_id, this_ptr_type);

  if (
    derived_struct.is_struct() &&
    to_struct_type(derived_struct).has_component(comp))
    return address_of_exprt(
      member_exprt(deref, comp, symbol_typet(base_sym->id)));

  if (
    derived_struct.is_struct() &&
    to_struct_type(derived_struct).has_component(vbase_offset_name(base_id)))
    return vbase_address(deref, base_id, symbol_typet(base_sym->id), true);

  exprt this_expr = symbol_exprt(this_id, this_ptr_type);
  this_expr.set("#derived_to_base", base_sym->id);
  return this_expr;
}

// The complete object's constructor stores the virtual base offsets, guarded by
// the hidden `__is_complete` flag, before any base constructor runs.
void clang_cpp_convertert::add_vbase_offset_wiring(
  const clang::CXXConstructorDecl &cxxcd,
  const code_typet &ctor_type,
  exprt::operandst &initializers)
{
  if (!ctor_needs_is_complete_param(cxxcd) || cxxcd.isDelegatingConstructor())
    return;

  const symbolt *this_sym =
    context.find_symbol(ctor_type.arguments().at(0).get("#identifier"));
  const symbolt *complete_sym =
    context.find_symbol(ctor_type.arguments().back().get("#identifier"));
  assert(this_sym && complete_sym);

  code_ifthenelset guard;
  guard.cond() = symbol_expr(*complete_sym);
  guard.then_case() = wire_vbase_offsets(symbol_expr(*this_sym));
  // Base constructors run after the offsets are stored, and the vptr
  // assignments after those.
  guard.set("#base_ctor_call_guard", true);
  initializers.push_back(guard);
}

// Store, in every "@vbaseoff@" component of the object `this_expr` addresses
// and of each subobject nested in it, the distance from that subobject to the
// object's own virtual base storage. Only the complete object's constructor
// does this, before any base constructor runs, since a base constructor may
// write through the shared base.
code_blockt clang_cpp_convertert::wire_vbase_offsets(const exprt &this_expr)
{
  code_blockt wiring;
  const dereference_exprt object(this_expr, this_expr.type());
  const struct_typet &complete =
    to_struct_type(ns.follow(this_expr.type().subtype()));
  std::function<void(const typet &, const exprt &)> wire =
    [&](const typet &type, const exprt &access) {
      const typet followed = ns.follow(type);
      if (!followed.is_struct())
        return;
      for (const auto &comp : to_struct_type(followed).components())
      {
        const std::string name = comp.get_name().as_string();
        if (comp.get_bool("is_vbase_offset"))
        {
          const std::string id = name.substr(VBASE_OFFSET_PREFIX.size());
          const typet &offset_type = comp.type();
          const irep_idt storage = vbase_storage_name(id);
          exprt storage_offset("pointer_offset", offset_type);
          storage_offset.copy_to_operands(address_of_exprt(member_exprt(
            object, storage, complete.get_component(storage).type())));
          exprt own_offset("pointer_offset", offset_type);
          own_offset.copy_to_operands(address_of_exprt(access));
          wiring.copy_to_operands(code_assignt(
            member_exprt(access, comp.get_name(), offset_type),
            minus_exprt(storage_offset, own_offset)));
        }
        else if (
          comp.get_bool("is_base_subobject") ||
          comp.get_bool("is_vbase_storage"))
          wire(comp.type(), member_exprt(access, comp.get_name(), comp.type()));
      }
    };
  wire(this_expr.type().subtype(), object);
  return wiring;
}

const symbolt *
clang_cpp_convertert::nontrivial_destructor(const clang::CXXRecordDecl *rec)
{
  const clang::CXXDestructorDecl *d = rec ? rec->getDestructor() : nullptr;
  if (!d || d->isTrivial())
    return nullptr;
  // ~X may have no symbol yet, e.g. when converting a method of X whose
  // signature names a template over X destroys an X member first (#13442):
  // declare it from its signature, as get_member_expr does.
  const symbolt *sym = nullptr;
  if (get_method_declaration(*d, sym))
    return nullptr;
  return sym;
}

static code_function_callt destructor_call(const symbolt &sym, exprt arg)
{
  exprt fn("symbol", sym.get_type());
  fn.identifier(sym.id);
  code_function_callt call;
  call.function() = std::move(fn);
  call.arguments().push_back(std::move(arg));
  return call;
}

const clang_cpp_convertert::this_mapt::mapped_type &
clang_cpp_convertert::method_this(const clang::CXXMethodDecl &md) const
{
  auto it = this_map.find(reinterpret_cast<std::size_t>(md.getFirstDecl()));
  assert(
    it != this_map.end() &&
    "method reached body synthesis without a registered `this`");
  return it->second;
}

bool clang_cpp_convertert::member_destructor(
  const clang::FieldDecl &field,
  const exprt &deref,
  code_blockt &calls)
{
  clang::QualType qt = field.getType();

  // An array member of class type has each element destroyed; peel the
  // (possibly nested) array dimensions to reach the element record type,
  // since QualType::getAsCXXRecordDecl returns null for array types.
  clang::QualType elem_qt = qt;
  while (const clang::ArrayType *at = ASTContext->getAsArrayType(elem_qt))
    elem_qt = at->getElementType();

  const symbolt *sym = nontrivial_destructor(elem_qt->getAsCXXRecordDecl());
  if (!sym)
    return false;

  typet field_type;
  if (get_type(qt, field_type))
    return true;

  std::string field_name;
  std::string field_id;
  get_decl_name(field, field_name, field_id);

  // C++ [class.dtor]/9: array elements are destroyed in reverse index
  // order.  Emit one destructor call per element, recursing into nested
  // arrays so every leaf element is destroyed.
  std::function<bool(const exprt &)> destroy = [&](const exprt &obj) -> bool {
    if (!ns.follow(obj.type()).is_array())
    {
      calls.copy_to_operands(destructor_call(*sym, address_of_exprt(obj)));
      return false;
    }
    const array_typet &arr_type = to_array_type(ns.follow(obj.type()));
    BigInt count;
    if (to_integer(arr_type.size(), count))
    {
      log_error("cannot determine array size for member dtor chain");
      return true;
    }
    for (BigInt i = count - 1; i >= 0; --i)
      if (
        destroy(
          index_exprt(obj, from_integer(i, index_type()), arr_type.subtype())))
        return true;
    return false;
  };
  return destroy(member_exprt(deref, field_name, field_type));
}

code_function_callt clang_cpp_convertert::base_destructor(
  const symbolt &sym,
  const clang::CXXRecordDecl &base,
  const clang::CXXMethodDecl &md)
{
  const auto &[this_id, this_ptr_type] = method_this(md);
  exprt deref =
    dereference_exprt(symbol_exprt(this_id, this_ptr_type), this_ptr_type);
  exprt this_expr = base_this(base, deref, this_id, this_ptr_type);
  gen_typecast(
    ns, this_expr, to_code_type(sym.get_type()).arguments().front().type());
  return destructor_call(sym, std::move(this_expr));
}

bool clang_cpp_convertert::subobject_destructors(
  const clang::CXXMethodDecl &md,
  std::vector<subobject_destructort> &out)
{
  const clang::CXXRecordDecl *parent = md.getParent();
  // A union has no bases, and its members are variant members, which its
  // destructor does not destroy (C++ [class.dtor]/9).
  if (!parent || !parent->hasDefinition() || parent->isUnion())
    return false;

  const auto &[this_id, this_ptr_type] = method_this(md);
  exprt deref =
    dereference_exprt(symbol_exprt(this_id, this_ptr_type), this_ptr_type);

  std::vector<const clang::CXXRecordDecl *> bases;
  for (const clang::CXXBaseSpecifier &base : parent->bases())
    if (!base.isVirtual())
      bases.push_back(base.getType()->getAsCXXRecordDecl());

  // Members, then direct non-virtual bases, each in reverse declaration order
  // (C++ [class.dtor]/9).
  llvm::SmallVector<const clang::FieldDecl *, 8> fields(parent->fields());
  for (const clang::FieldDecl *field : llvm::reverse(fields))
  {
    subobject_destructort d{bases.size() + field->getFieldIndex(), {}};
    if (member_destructor(*field, deref, d.calls))
      return true;
    if (d.calls.has_operands())
      out.push_back(std::move(d));
  }

  for (std::size_t i = bases.size(); i-- > 0;)
    if (const symbolt *sym = nontrivial_destructor(bases[i]))
    {
      subobject_destructort d{i, {}};
      d.calls.copy_to_operands(base_destructor(*sym, *bases[i], md));
      out.push_back(std::move(d));
    }

  return false;
}

/// The position in construction order of the subobject \p init builds, as
/// subobject_destructors numbers them; \p bases are the direct non-virtual
/// bases in declaration order.
static std::size_t construction_position(
  const clang::CXXCtorInitializer &init,
  const std::vector<const clang::Type *> &bases)
{
  if (init.isBaseInitializer())
  {
    const clang::Type *t =
      init.getBaseClass()->getCanonicalTypeUnqualified().getTypePtr();
    return std::find(bases.begin(), bases.end(), t) - bases.begin();
  }
  const clang::FieldDecl *field =
    init.isIndirectMemberInitializer()
      ? llvm::cast<clang::FieldDecl>(init.getIndirectMember()->chain().front())
      : init.getMember();
  return bases.size() + field->getFieldIndex();
}

namespace
{
/// Finds user code that can throw or catch: a throw, a try, or a dynamic_cast
/// to a reference, which throws std::bad_cast. The operational models are
/// system headers; an exception they throw is observable only where user
/// code catches it.
class exception_findert : public clang::RecursiveASTVisitor<exception_findert>
{
public:
  explicit exception_findert(const clang::SourceManager &sm) : sm(sm)
  {
  }

  bool found = false;

  bool VisitCXXThrowExpr(clang::CXXThrowExpr *e)
  {
    return !in_user_code(e);
  }

  bool VisitCXXTryStmt(clang::CXXTryStmt *s)
  {
    return !in_user_code(s);
  }

  bool VisitCXXDynamicCastExpr(clang::CXXDynamicCastExpr *e)
  {
    return !(e->getTypeAsWritten()->isReferenceType() && in_user_code(e));
  }

private:
  const clang::SourceManager &sm;

  bool in_user_code(const clang::Stmt *s)
  {
    found = !sm.isInSystemHeader(s->getBeginLoc());
    return found;
  }
};
} // namespace

namespace
{
/// Finds a class with a polymorphic virtual base.
class polymorphic_vbase_findert
  : public clang::RecursiveASTVisitor<polymorphic_vbase_findert>
{
public:
  bool found = false;

  bool VisitCXXRecordDecl(clang::CXXRecordDecl *rd)
  {
    if (!rd->hasDefinition() || rd->isDependentType())
      return true;
    found = std::any_of(
      rd->vbases_begin(),
      rd->vbases_end(),
      [](const clang::CXXBaseSpecifier &spec) {
        const clang::CXXRecordDecl *vb = spec.getType()->getAsCXXRecordDecl();
        return !vb || vb->isPolymorphic();
      });
    return !found;
  }
};
} // namespace

bool clang_cpp_convertert::uses_vbase_offsets()
{
  if (!vbase_offsets)
  {
    polymorphic_vbase_findert finder;
    finder.TraverseDecl(ASTContext->getTranslationUnitDecl());
    vbase_offsets = !finder.found;
  }
  return *vbase_offsets;
}

bool clang_cpp_convertert::flattens_virtual_bases(bool has_virtual_bases)
{
  return has_virtual_bases && !uses_vbase_offsets();
}

bool clang_cpp_convertert::user_code_uses_exceptions()
{
  if (!uses_exceptions)
  {
    exception_findert finder(ASTContext->getSourceManager());
    finder.TraverseDecl(ASTContext->getTranslationUnitDecl());
    uses_exceptions = finder.found;
  }
  return *uses_exceptions;
}

static bool cannot_throw(const clang::CXXConstructorDecl &cd)
{
  const auto *fpt =
    llvm::dyn_cast<const clang::FunctionProtoType>(cd.getType().getTypePtr());
  return fpt &&
         !clang::isUnresolvedExceptionSpec(fpt->getExceptionSpecType()) &&
         fpt->canThrow() == clang::CT_Cannot;
}

static code_blockt catch_all_handler()
{
  code_blockt handler;
  handler.type().set("ellipsis", 1);
  handler.set("exception_id", "ellipsis");
  handler.copy_to_operands(code_skipt());
  return handler;
}

/// catch (...) { <destroy each built subobject, newest first> }
static code_blockt destroy_built_subobjects(
  const exprt &built,
  const std::vector<clang_cpp_convertert::subobject_destructort> &dtors)
{
  code_blockt handler = catch_all_handler();
  for (const auto &d : dtors)
  {
    code_ifthenelset destroy;
    destroy.cond() =
      binary_relation_exprt(built, ">", from_integer(d.position, built.type()));
    destroy.then_case() = d.calls;
    handler.move_to_operands(destroy);
  }
  return handler;
}

codet clang_cpp_convertert::rethrowing_catch(
  const code_blockt &tried,
  code_blockt handler)
{
  exprt rethrow = side_effect_exprt("cpp-throw", empty_typet());
  convert_expression_to_code(rethrow);
  handler.move_to_operands(rethrow);

  codet guarded("cpp-catch");
  guarded.location() = tried.location();
  guarded.copy_to_operands(tried, handler);
  return guarded;
}

bool clang_cpp_convertert::destroy_object_on_body_unwind(
  const clang::CXXConstructorDecl &cd,
  std::size_t body_start,
  code_blockt &body)
{
  // The destructor may be declared after cd and not converted yet.
  const clang::CXXDestructorDecl *dd = cd.getParent()->getDestructor();
  exprt::operandst &ops = body.operands();
  if (!dd || dd->isTrivial() || body_start == ops.size())
    return false;

  code_function_callt call;
  if (get_ctor_dtor_ref(*dd, call.function()))
    return true;

  code_blockt tried;
  tried.location() = body.location();
  tried.operands().assign(
    std::make_move_iterator(ops.begin() + body_start),
    std::make_move_iterator(ops.end()));
  ops.erase(ops.begin() + body_start, ops.end());

  const auto &[this_id, this_ptr_type] = method_this(cd);
  exprt this_expr = symbol_exprt(this_id, this_ptr_type);
  gen_typecast(
    ns, this_expr, to_code_type(call.function().type()).arguments()[0].type());
  call.arguments().push_back(this_expr);
  code_blockt handler = catch_all_handler();
  handler.move_to_operands(call);
  body.copy_to_operands(rethrowing_catch(tried, std::move(handler)));
  return false;
}

bool clang_cpp_convertert::unwind_constructed_subobjects(
  const clang::CXXConstructorDecl &cd,
  const std::vector<std::size_t> &starts,
  code_blockt &body)
{
  if (cannot_throw(cd) || !user_code_uses_exceptions())
    return false;

  // [except.ctor]/4: the delegation completed the object, so a throw from the
  // body destroys it whole.
  if (cd.isDelegatingConstructor())
    return destroy_object_on_body_unwind(cd, starts.back(), body);

  std::vector<subobject_destructort> dtors;
  if (subobject_destructors(cd, dtors))
    return true;
  if (dtors.empty())
    return false;

  const clang::CXXRecordDecl &parent = *cd.getParent();
  std::vector<const clang::Type *> bases;
  for (const clang::CXXBaseSpecifier &base : parent.bases())
    if (!base.isVirtual())
      bases.push_back(
        base.getType()->getCanonicalTypeUnqualified().getTypePtr());

  // The subobjects before `built` in construction order are complete.
  const locationt &location = body.location();
  symbolt built_sym;
  get_default_symbol(
    built_sym,
    get_modulename_from_path(location.file().as_string()),
    size_type(),
    "subobjects_built$",
    method_this(cd).first + "_subobjects_built$",
    location);
  built_sym.lvalue = true;
  const exprt built = symbol_expr(*context.move_symbol_to_context(built_sym));

  auto progress = [&](std::size_t n) {
    code_assignt assign(built, from_integer(n, built.type()));
    assign.set("#construction_progress", true);
    return assign;
  };

  // Mark the start of each base and member initializer, then of the body. A
  // virtual base is not numbered, and is not destroyed here.
  exprt::operandst &ops = body.operands();
  const std::size_t fields =
    std::distance(parent.field_begin(), parent.field_end());
  ops.insert(ops.begin() + starts.back(), progress(bases.size() + fields));
  std::size_t i = starts.size() - 1;
  for (auto it = cd.init_rbegin(); it != cd.init_rend(); ++it)
  {
    const std::size_t start = starts[--i];
    if (!(*it)->isBaseInitializer() || !(*it)->isBaseVirtual())
      ops.insert(
        ops.begin() + start, progress(construction_position(**it, bases)));
  }

  codet guarded =
    rethrowing_catch(body, destroy_built_subobjects(built, dtors));
  guarded.set("#subobject_unwind", true);
  guarded.location() = location;

  code_blockt wrapped;
  wrapped.location() = location;
  code_declt decl(built);
  decl.operands().push_back(from_integer(0, built.type()));
  wrapped.move_to_operands(decl, guarded);
  body.swap(wrapped);
  return false;
}

bool clang_cpp_convertert::insert_constructor_initializers(
  const clang::CXXConstructorDecl &cd,
  exprt::operandst &initializers,
  std::vector<std::size_t> starts,
  const symbolt *array_init_sym,
  code_blockt &body)
{
  for (exprt &initializer : initializers)
    convert_expression_to_code(initializer);

  // Insert initializers at the beginning of the body
  body.operands().insert(
    body.operands().begin(), initializers.begin(), initializers.end());
  starts.push_back(initializers.size());
  if (array_init_sym)
  {
    /* Need to declare the temp symbol for array initialization if it has
     * been used. */
    code_declt init_decl(symbol_expr(*array_init_sym));
    body.operands().insert(body.operands().begin(), init_decl);
    for (std::size_t &start : starts)
      ++start;
  }

  return unwind_constructed_subobjects(cd, starts, body);
}

bool clang_cpp_convertert::build_destructor_chain(
  const clang::CXXDestructorDecl &dd,
  code_blockt &body)
{
  std::vector<subobject_destructort> dtors;
  if (subobject_destructors(dd, dtors))
    return true;
  for (subobject_destructort &d : dtors)
    for (exprt &call : d.calls.operands())
      body.move_to_operands(call);

  // Virtual base subobjects, reverse declaration order.
  // ESBMC does not model the Itanium D1/D2 destructor split, so virtual bases
  // are called unconditionally. Diamond hierarchies with non-trivial virtual-
  // base destructors are not yet supported (nontrivial_destructor skips
  // trivial ones, so structural-only diamond tests are safe).
  const clang::CXXRecordDecl *parent = dd.getParent();
  if (!parent || !parent->hasDefinition())
    return false;
  for (const clang::CXXBaseSpecifier &vbase : llvm::reverse(parent->vbases()))
  {
    const clang::CXXRecordDecl *rec = vbase.getType()->getAsCXXRecordDecl();
    if (const symbolt *sym = nontrivial_destructor(rec))
      body.copy_to_operands(base_destructor(*sym, *rec, dd));
  }
  return false;
}

bool clang_cpp_convertert::build_lambda_static_invoker(
  const clang::CXXMethodDecl &invoker,
  exprt &new_expr)
{
  const clang::CXXRecordDecl *closure = invoker.getParent();
  const clang::CXXMethodDecl *call_op = closure->getLambdaCallOperator();
  if (call_op == nullptr)
    return true;

  typet closure_type;
#if CLANG_VERSION_MAJOR >= 22
  clang::QualType closure_qual_type =
    closure->getASTContext().getCanonicalTagType(closure);
  if (get_type(*closure_qual_type.getTypePtr(), closure_type))
#else
  if (get_type(*closure->getTypeForDecl(), closure_type))
#endif
    return true;

  exprt callee;
  if (get_decl_ref(*call_op, callee))
    return true;

  // The lambda is captureless -- that is the only way a static invoker is
  // formed -- so the closure carries no state and a fresh one is as good as
  // the original.
  symbolt &obj = anon_symbol.new_symbol(context, closure_type, "lambda_self");
  obj.lvalue = true;
  obj.file_local = true;

  side_effect_expr_function_callt call;
  call.function() = callee;
  call.type() = static_cast<const code_typet &>(callee.type()).return_type();
  call.arguments().push_back(address_of_exprt(symbol_expr(obj)));
  for (const auto *param : invoker.parameters())
  {
    exprt arg;
    if (get_decl_ref(*param, arg))
      return true;
    call.arguments().push_back(arg);
  }

  code_blockt body;
  body.copy_to_operands(code_declt(symbol_expr(obj)));
  if (call.type().is_empty())
  {
    codet expr_stmt("expression");
    expr_stmt.copy_to_operands(call);
    body.move_to_operands(expr_stmt);
  }
  else
  {
    code_returnt ret;
    ret.return_value() = std::move(call);
    body.copy_to_operands(ret);
  }

  new_expr = std::move(body);
  return false;
}

/* A prvalue of the member's own class initialises the member itself
 * ([dcl.init]/17.6.1), so the temporary clang binds it to never exists:
 * converting that binding constructed or copied into a second object and then
 * destroyed it. Peels a default member initializer, parentheses, a transparent
 * braced list ([dcl.init.list]/3.2), a prvalue qualification or converting
 * cast, and the copy clang marks elidable before C++17, which it elides. */
static const clang::Expr *peel_initializer_wrapper(const clang::Expr *e)
{
  if (const auto *dflt = llvm::dyn_cast<clang::CXXDefaultInitExpr>(e))
    return dflt->getExpr();
  if (const auto *ewc = llvm::dyn_cast<clang::ExprWithCleanups>(e))
    return ewc->getSubExpr();
  if (const auto *bind = llvm::dyn_cast<clang::CXXBindTemporaryExpr>(e))
    return bind->getSubExpr();
  if (const auto *paren = llvm::dyn_cast<clang::ParenExpr>(e))
    return paren->getSubExpr();
  if (const auto *ile = llvm::dyn_cast<clang::InitListExpr>(e))
    return ile->isTransparent() ? ile->getInit(0) : nullptr;
  if (const auto *cast = llvm::dyn_cast<clang::CastExpr>(e))
    return !cast->isGLValue() &&
               (cast->getCastKind() == clang::CK_ConstructorConversion ||
                cast->getCastKind() == clang::CK_NoOp)
             ? cast->getSubExpr()
             : nullptr;
  return nullptr;
}

static const clang::Expr *peel_elided_copy(const clang::Expr *e)
{
  const auto *ctor = llvm::dyn_cast<clang::CXXConstructExpr>(e);
  if (!ctor || !ctor->isElidable() || ctor->getNumArgs() != 1)
    return nullptr;
  const auto *mte = llvm::dyn_cast<clang::MaterializeTemporaryExpr>(
    ctor->getArg(0)->IgnoreImpCasts());
  return mte ? mte->getSubExpr()->IgnoreImpCasts() : nullptr;
}

static const clang::Expr &member_result_object(const clang::Expr &init)
{
  const clang::Expr *e = &init;
  for (const clang::Expr *next = e; next;)
  {
    e = next;
    next = peel_initializer_wrapper(e);
    if (!next)
      next = peel_elided_copy(e);
  }
  return *e;
}

/* The copies clang marks elidable before C++17, of a variable's initializer,
 * a returned value or a by-value argument, are elided: the object is
 * initialised from the innermost copy's source, as C++17 requires
 * ([dcl.init]/17.6.1, [stmt.return], [expr.call]/7), and what remains is the
 * C++17 form. Converting a copy built a second object and destroyed it. A
 * copy's source can wrap another copy, as in `C(C(1))`. */
const clang::Expr &
clang_cpp_convertert::elided_copy_source(const clang::Expr &init)
{
  // Its conversion elides the copies, and needs to know that a `this` in it
  // names the object being initialized.
  if (llvm::isa<clang::CXXDefaultInitExpr>(init))
    return init;

  const clang::Expr *source = &init;
  for (const clang::Expr *e = &init; e;)
  {
    if (const clang::Expr *copied = peel_elided_copy(e))
      source = e = copied;
    else
      e = peel_initializer_wrapper(e);
  }
  return *source;
}

bool clang_cpp_convertert::get_member_initializer(
  const clang::Expr &member_init,
  const typet &member_type,
  exprt &rhs)
{
  // member_result_object peels the use of a default member initializer.
  llvm::SaveAndRestore<const clang::Expr *> use(
    default_use,
    llvm::isa<clang::CXXDefaultInitExpr>(member_init)
      ? enter_default(member_init)
      : default_use);
  const clang::Expr &init = member_result_object(member_init);
  const auto *ctor_expr = llvm::dyn_cast<clang::CXXConstructExpr>(&init);
  if (
    ctor_expr && zero_initialises(init) && ctor_expr->getConstructor() &&
    ctor_expr->getConstructor()->isTrivial())
  {
    // member_type may be a symbolic tag; resolve it so gen_zero walks the
    // real struct/array.
    rhs = gen_zero(get_complete_type(member_type, ns));
    return false;
  }

  return get_expr(init, rhs);
}

/// Whether \p init gives an object its value without a constructor that has a
/// body: `A{x}` or `A(x)` for an aggregate A, or `A()` when the default
/// constructor of A is trivial.
static bool initialises_by_value(const clang::Expr &init)
{
  const clang::Expr &value = member_result_object(init);
  if (const auto *ctor = llvm::dyn_cast<clang::CXXConstructExpr>(&value))
    return zero_initialises(value) && ctor->getConstructor()->isTrivial();
  return llvm::isa<clang::InitListExpr>(value) ||
         llvm::isa<clang::CXXParenListInitExpr>(value);
}

/// Convert the initializer of a base subobject to a call of its constructor or,
/// for a base that is initialised by value, to an assignment. \p this_id is the
/// `this` parameter of the derived class's constructor.
bool clang_cpp_convertert::get_base_initializer(
  const clang::CXXCtorInitializer &init,
  const irep_idt &this_id,
  exprt &initializer)
{
  const clang::CXXRecordDecl *base = init.getBaseClass()->getAsCXXRecordDecl();
  std::string base_name;
  std::string base_id;
  if (base)
    get_decl_name(*base, base_name, base_id);

  if (base && initialises_by_value(*init.getInit()))
  {
    const symbol_typet base_type(base_id);
    exprt value;
    if (get_member_initializer(*init.getInit(), base_type, value))
      return true;
    const exprt self = symbol_expr(*context.find_symbol(this_id));
    exprt target = base_this(
      *base, dereference_exprt(self, self.type()), this_id, self.type());
    gen_typecast(ns, target, gen_pointer_type(base_type));
    initializer = side_effect_exprt("assign", base_type);
    initializer.copy_to_operands(
      dereference_exprt(target, target.type()), value);
    // The vptr assignments follow the construction of all bases.
    initializer.set("#is_base_ctor_call", true);
    return false;
  }

  // Add additional annotation for `this` parameter
  initializer.derived_this_arg(this_id);
  initializer.base_ctor_derived(true);
  // Route the base ctor `this` structurally through the nested "@base@<id>"
  // subobject, or through the "@vbase@<id>" storage of a virtual base. See
  // #1866, #3894.
  if (base)
    initializer.set(
      "#base_subobject",
      init.isBaseVirtual() ? vbase_storage_name(base_id)
                           : base_subobject_name(base_id));
  return get_expr(*init.getInit(), initializer);
}

bool clang_cpp_convertert::get_function_body(
  const clang::FunctionDecl &fd,
  exprt &new_expr,
  const code_typet &ftype)
{
  // Clang leaves a lambda's static invoker bodyless in the AST -- the
  // forwarding body is synthesised in CodeGen, which never runs here -- so a
  // captureless lambda converted to a function pointer called into an empty
  // function (issue #4077).
  if (
    const auto *md = llvm::dyn_cast<clang::CXXMethodDecl>(&fd);
    md && md->isLambdaStaticInvoker())
    return build_lambda_static_invoker(*md, new_expr);

  // For implicit or explicitly-defaulted destructors, Clang does not
  // synthesise a body (hasBody() returns false), leaving symbol.value as nil.
  // Start with an empty block; the member/base destructor chain is appended
  // below by build_destructor_chain, matching C++ [class.dtor]/9 semantics.
  // Implicit/defaulted destructors have no AST body; synthesise an empty one.
  // All other bodyless functions are declarations only — skip them.
  if (!fd.hasBody())
  {
    if (
      fd.getKind() != clang::Decl::CXXDestructor ||
      (!fd.isImplicit() && !fd.isExplicitlyDefaulted()))
      return false;
    new_expr = code_blockt();
  }
  else
  {
    // Retrieve the mapping between captured variables and the members that
    // store their values or references. Must be populated before parsing the
    // body so that cap_map lookups inside the body translation succeed.
    if (
      const auto *md = llvm::dyn_cast<clang::CXXMethodDecl>(&fd);
      md && (md->getParent()->getLambdaCallOperator() == md))

    {
      field_mapt captures;
      clang::FieldDecl *thisCapture{};
      md->getParent()->getCaptureFields(captures, thisCapture);

      std::size_t address = reinterpret_cast<std::size_t>(md->getFirstDecl());
      cap_map[address] =
        std::pair<field_mapt, clang::FieldDecl *>(captures, thisCapture);
    }

    if (clang_c_convertert::get_function_body(fd, new_expr, ftype))
      return true;
  }

  if (new_expr.statement() != "block" && new_expr.statement() != "cpp-catch")
    return false;

  // A constructor/destructor may use a function-try-block; its body is then a
  // `cpp-catch` whose first operand is the try block and whose remaining
  // operands are the handlers. The member/base initializers and the destructor
  // chain operate on that try block, so `body` points at it in that case.
  const bool function_try_block = new_expr.statement() == "cpp-catch";
  code_blockt &body = function_try_block
                        ? to_code_block(to_code(new_expr.op0()))
                        : to_code_block(to_code(new_expr));

  // Clang leaves the body of an implicit union copy/move assignment without
  // the object-representation copy ([class.copy.assign]/12); CodeGen adds it.
  if (
    const auto *md = llvm::dyn_cast<clang::CXXMethodDecl>(&fd);
    md && (md->isImplicit() && md->getParent()->isUnion() &&
           (md->isCopyAssignmentOperator() || md->isMoveAssignmentOperator())))
  {
    const auto &args = ftype.arguments();
    const typet &other_type = args.at(1).type();
    exprt rhs = dereference_exprt(
      symbol_exprt(args.at(1).cmt_identifier(), other_type),
      other_type.subtype());
    code_assignt copy(
      dereference_exprt(
        symbol_exprt(args.at(0).cmt_identifier(), args.at(0).type()),
        args.at(0).type().subtype()),
      rhs);
    copy.location() = body.location();
    body.operands().insert(body.operands().begin(), copy);
  }

  // if it's a constructor, check for initializers
  if (fd.getKind() == clang::Decl::CXXConstructor)
  {
    const clang::CXXConstructorDecl &cxxcd =
      static_cast<const clang::CXXConstructorDecl &>(fd);

    log_debug(
      "c++",
      "Class {} ctor {} has {} initializers",
      cxxcd.getParent()->getNameAsString(),
      cxxcd.getNameAsString(),
      cxxcd.getNumCtorInitializers());

    // Resize the number of operands
    exprt::operandst initializers;
    initializers.reserve(cxxcd.getNumCtorInitializers());

    /* State to track initialization of array member initializers. */
    symbolt *array_init_sym = nullptr; /* temp symbol for array init */
    /* track whether the temp symbol is up to date. */
    bool init_sym_uptodate = true;

    add_vbase_offset_wiring(cxxcd, ftype, initializers);

    // Parse the initializers, if any

    // `init` type is clang::CXXCtorInitializer
    // Where each initializer's code starts in `initializers`.
    std::vector<std::size_t> starts;
    llvm::SaveAndRestore<bool> ctor_init(in_ctor_initializer, true);
    for (auto *init : cxxcd.inits())
    {
      starts.push_back(initializers.size());
      exprt initializer;

      if (init->isDelegatingInitializer())
      {
        /* The "A(1)" initializer here is a delegating initializer.
         * There can only be one initializer in that case.
         *
         * struct A {
         *   A() : A(1) {}
         *   A(int);
         * }
         */
        assert(cxxcd.getNumCtorInitializers() == 1);

        initializer.set(
          "#delegating_ctor_this", ftype.arguments().at(0).get("#identifier"));
        initializer.set("#delegating_ctor", 1);
        // For a class with virtual bases, a delegating constructor must pass
        // its own completeness on to the target constructor (C1->C1, C2->C2):
        // a base-object delegating ctor must not let the target re-initialise
        // the virtual base. Forward the enclosing ctor's `__is_complete`. #938
        if (ctor_needs_is_complete_param(cxxcd))
          initializer.set(
            "#delegating_ctor_is_complete",
            ftype.arguments().back().get("#identifier"));
        if (get_expr(*init->getInit(), initializer))
          return true;
        initializers.push_back(initializer);
        init_sym_uptodate = false;
      }
      else if (init->isBaseInitializer())
      {
        if (
          get_base_initializer(
            *init, ftype.arguments().at(0).get("#identifier"), initializer))
          return true;

        // A virtual base subobject is initialised only by the most-derived
        // (complete-object) constructor. Guard its initializer with the hidden
        // `__is_complete` flag so base-object constructor calls skip it, per
        // [class.base.init]/7 and the Itanium C1/C2 split. See #938.
        if (init->isBaseVirtual())
        {
          const irep_idt is_complete_id =
            ftype.arguments().back().get("#identifier");
          symbolt *s = context.find_symbol(is_complete_id);
          assert(s);
          convert_expression_to_code(initializer);
          code_ifthenelset guard;
          guard.cond() = symbol_expr(*s);
          guard.then_case() = to_code(initializer);
          // Tag so gen_vptr_initializations still treats this as a leading
          // base-subobject constructor call and inserts the vptr assignments
          // *after* it (the guard's op0 is the condition, not the call).
          guard.set("#base_ctor_call_guard", true);
          initializer.swap(guard);
        }

        initializers.push_back(initializer);
        init_sym_uptodate = false;
      }
      else if (
        init->isMemberInitializer() || init->isIndirectMemberInitializer())
      {
        // parsing non-static member initializer. A member reached through an
        // anonymous union or struct is an IndirectFieldDecl, for which clang
        // sets isIndirectMemberInitializer instead; getAnyMember() yields the
        // underlying FieldDecl for both (#7560).
        const clang::FieldDecl *member_decl = init->getAnyMember();

        exprt member;
        member.set("#member_init", 1);
        if (get_decl_ref(*member_decl, member))
          return true;

        // get_decl_ref resolves a bitfield FieldDecl to its underlying integer
        // type. Mirror the wrapping done by get_member_expr so the LHS
        // carries the #bitfield/width-N marker symex relies on; otherwise
        // symex routes through dereferencet's non-scalar path and produces
        // spurious bounds / alignment VCCs on bitfield members. See #4281.
        if (wrap_bitfield_type_if_needed(*member_decl, member.type()))
          return true;

        // A member of an anonymous union/struct is not a component of the
        // enclosing class: the anonymous field is, and the member sits inside
        // it. IndirectFieldDecl::chain() runs outermost-first and ends at the
        // member itself, so walking it yields this-><anon>.m; building
        // this->m directly reads at the wrong offset (#7560).
        if (init->isIndirectMemberInitializer())
        {
          exprt path;
          bool rooted = false;
          for (const clang::NamedDecl *nd : init->getIndirectMember()->chain())
          {
            const auto *link = llvm::dyn_cast<clang::FieldDecl>(nd);
            if (!link)
              return true;
            exprt hop;
            if (get_decl_ref(*link, hop))
              return true;
            if (!rooted)
            {
              build_member_from_component(fd, hop);
              path = hop;
              rooted = true;
            }
            else
              path = member_exprt(path, hop.name(), hop.type());
          }
          member = path;
        }
        else
          build_member_from_component(fd, member);
        size_flexible_array_member(*member_decl, member.type());

        // set #member_init flag again, as it has been cleared between the first
        // call...
        member.set("#member_init", 1);

        exprt rhs;
        rhs.set("#member_init", 1);

        /* `m()` in a mem-initializer value-initializes m. For a class type
         * whose default ctor is trivial (thus not user-provided) this is
         * exactly zero-initialization, [dcl.init.general]/8; and the implicit
         * ctor has no GOTO body, so emitting the call would havoc m and leave
         * it nondeterministic (#4243). */
        if (get_member_initializer(*init->getInit(), member.type(), rhs))
          return true;

        /* We can't assign to arrays, dereference() will choke. */
        if (is_array_like(member.type()))
        {
          /* Instead, introduce a single new symbol 'array_init$' of the class's
           * type, and encode the following sequence:
           *
           *  0. array_init$ = *this;
           *  1. array_init$.member = rhs;
           *  2. *this = array_init$;
           *
           * Where possible, we leave out instruction 0, i.e., if the previous
           * initializer already was an array and at the very beginning. This is
           * tracked via the boolean 'init_sym_uptodate'.
           *
           * Step 2. is necessary after each member, because the next
           * initializer can legally expect previous members obtained via the
           * (this) pointer to have already been initialized. */
          const exprt &this_ptr = member.op0(); /* the (this) pointer */
          const struct_union_typet &this_type =
            to_struct_union_type(ns.follow(this_ptr.type().subtype()));

          if (!array_init_sym)
          {
            symbolt new_symbol;
            new_symbol.name = "array_init$";
            new_symbol.id = id2string(this_ptr.identifier()) + "_array_init$";
            new_symbol.set_type(migrate_type(this_ptr.type().subtype()));
            if (context.move(new_symbol, array_init_sym))
            {
              log_error(
                "Duplicate temporary array symbol for initializer in {}",
                __func__);
              abort();
            }
            assert(array_init_sym);
          }

          exprt this_sym = dereference_exprt(this_ptr, this_ptr.type());
          exprt init_sym = symbol_expr(*array_init_sym);

          if (!init_sym_uptodate)
          {
            /* 0. array_init$ = *this; */
            side_effect_exprt update("assign", this_type);
            update.copy_to_operands(init_sym, this_sym);
            initializers.push_back(update);
            init_sym_uptodate = true;
          }

          exprt new_member = member;
          new_member.op0() = init_sym;

          /* 1. array_init$.member = rhs; */
          const bool is_ctor_call = rhs.id() == "sideeffect" &&
                                    rhs.statement() == "function_call" &&
                                    rhs.get_bool("constructor");

          /* Construct every leaf element, whatever the extent. Constructing
           * only element 0 is not a cheaper approximation but an unsound one:
           * destruction is not bounded to match, so the skipped elements are
           * destroyed having never been constructed, and any element type
           * holding a resource then reports a spurious violation (#6574).
           * An extent that is not a compile-time constant cannot be unrolled,
           * so it keeps the single-element fallback. */
          const bool is_fixed_array = ns.follow(new_member.type()).is_array();
          bool has_constant_extent = is_fixed_array;
          for (typet t = ns.follow(new_member.type()); t.is_array();
               t = ns.follow(to_array_type(t).subtype()))
          {
            BigInt dim;
            if (to_integer(to_array_type(t).size(), dim))
            {
              has_constant_extent = false;
              break;
            }
          }

          if (is_ctor_call && has_constant_extent)
          {
            /* A single CXXConstructExpr for an array member stands for
             * constructing *every* element (e.g. `B b_array[2];` runs B's
             * default ctor twice).  adjust_side_effect_assign lowers an
             * `array = ctor()` assign to a single `ctor(&array)` call, which
             * only constructs element 0.  Emit one per-element assign instead
             * so every leaf element is constructed, recursing into nested
             * arrays.  Mirrors the static/local path in clang_cpp_main.cpp. */
            std::function<void(const exprt &)> construct_elements =
              [&](const exprt &arr) {
                const array_typet &arr_type =
                  to_array_type(ns.follow(arr.type()));
                BigInt count;
                if (to_integer(arr_type.size(), count))
                {
                  log_error("cannot determine array size for member ctor init");
                  abort();
                }

                const typet &elem_type = arr_type.subtype();
                for (BigInt idx = 0; idx < count; ++idx)
                {
                  index_exprt element(
                    arr, from_integer(idx, index_type()), elem_type);
                  if (ns.follow(elem_type).is_array())
                  {
                    construct_elements(element);
                    continue;
                  }
                  side_effect_exprt elem_init("assign", elem_type);
                  elem_init.copy_to_operands(element, rhs);
                  elem_init.location() = new_expr.location();
                  initializers.push_back(elem_init);
                }
              };
            construct_elements(new_member);
          }
          else
          {
            initializer = side_effect_exprt("assign", new_member.type());
            initializer.move_to_operands(new_member, rhs);
            initializer.location() = new_expr.location();
            initializers.push_back(initializer);
          }

          /* 2. *this = array_init$; */
          initializer = side_effect_exprt("assign", this_sym.type());
          initializer.move_to_operands(this_sym, init_sym);
          initializer.location() = new_expr.location();
          initializers.push_back(initializer);
        }
        else
        {
          initializer = side_effect_exprt("assign", member.type());
          initializer.move_to_operands(member, rhs);
          initializer.location() = new_expr.location();
          initializers.push_back(initializer);
          init_sym_uptodate = false;
        }
      }
      else
      {
        log_error("Unsupported initializer in {}", __func__);
        abort();
      }
    }

    if (
      insert_constructor_initializers(
        cxxcd, initializers, starts, array_init_sym, body))
      return true;
  }

  // if it's a destructor, append the implicit chain of member-subobject
  // and base-subobject destructor calls.
  else if (
    (fd.getKind() == clang::Decl::CXXDestructor) &&
    build_destructor_chain(
      static_cast<const clang::CXXDestructorDecl &>(fd), body))

    return true;

  // C++ [except.handle]/15: if control reaches the end of a handler of a
  // constructor's or destructor's function-try-block, the currently handled
  // exception is rethrown — a handler there cannot swallow an exception raised
  // while constructing/destroying a base or member subobject. Append an
  // implicit `throw;` to each handler to model this.
  if (
    function_try_block && (fd.getKind() == clang::Decl::CXXConstructor ||
                           fd.getKind() == clang::Decl::CXXDestructor))
  {
    codet::operandst &ops = new_expr.operands();
    for (std::size_t i = 1; i < ops.size(); i++)
    {
      code_blockt &handler = to_code_block(to_code(ops[i]));
      exprt rethrow = side_effect_exprt("cpp-throw", empty_typet());
      convert_expression_to_code(rethrow);
      handler.operands().push_back(rethrow);
    }
  }

  return false;
}

void clang_cpp_convertert::annotate_exception_specification(
  const clang::FunctionDecl &fd,
  typet &type)
{
  const auto *fpt =
    llvm::dyn_cast<const clang::FunctionProtoType>(fd.getType().getTypePtr());
  if (!fpt || !fpt->hasExceptionSpec())
    return;

  // A C++ exception specification constrains the function boundary, not any
  // region of its body. Record it as metadata on the function type so it
  // survives serialization and stays attached to the function frame. The
  // allowed-type ids for a dynamic specification are derived later, in
  // clang_cpp_adjust, where the namespace is available for base-class lookup;
  // here we only stash the raw exception types.
  if (fpt->hasNoexceptExceptionSpec())
  {
    // noexcept / noexcept(true) / noexcept(expr): only restrictive when the
    // function actually cannot throw. noexcept(false) (and any noexcept(expr)
    // evaluating to false) leaves the function potentially throwing, so it
    // gets no metadata. canThrow() resolves the expression for us; a still
    // value-dependent result is treated conservatively as throwing.
    if (fpt->canThrow() == clang::CT_Cannot)
      type.set(exception_specificationt::kind_attribute(), "non_throwing");
  }
  else if (fpt->hasDynamicExceptionSpec())
  {
    // Legacy dynamic spec throw(T...) (incl. empty throw()): violation calls
    // std::unexpected.
    type.set(exception_specificationt::kind_attribute(), "dynamic");
    irept &decl = type.add("exception_spec_decl");
    decl.get_sub().clear();
    for (unsigned i = 0; i < fpt->getNumExceptions(); i++)
    {
      typet exc_type;
      if (get_type(fpt->getExceptionType(i), exc_type))
        continue;
      decl.get_sub().push_back(exc_type);
    }
  }
}

bool clang_cpp_convertert::get_function_this_pointer_param(
  const clang::CXXMethodDecl &cxxmd,
  code_typet::argumentst &params)
{
  // Parse this pointer
  code_typet::argumentt this_param;
  if (get_type(cxxmd.getThisType(), this_param.type()))
    return true;

  locationt location_begin;
  get_location_from_decl(cxxmd, location_begin);

  std::string id;
  std::string name;
  get_decl_name(cxxmd, name, id);

  name = "this";
  id += name;

  this_param.cmt_base_name(name);
  this_param.cmt_identifier(id);

  // Add 'this' as the first parameter to the list of params
  params.insert(params.begin(), this_param);

  // If the method is not defined, we don't need to add it's parameter
  // to the context, they will never be used
  if (!cxxmd.isDefined())
    return false;

  symbolt param_symbol;
  get_default_symbol(
    param_symbol,
    get_modulename_from_path(location_begin.file().as_string()),
    this_param.type(),
    name,
    id,
    location_begin);

  param_symbol.lvalue = true;
  param_symbol.is_parameter = true;
  param_symbol.file_local = true;

  // Save the method address and name of this pointer on the this pointer map
  std::size_t address = reinterpret_cast<std::size_t>(cxxmd.getFirstDecl());
  this_map[address] = std::pair<std::string, typet>(
    param_symbol.id.as_string(), this_param.type());

  context.move_symbol_to_context(param_symbol);
  return false;
}

bool clang_cpp_convertert::get_cxx_constructor_is_complete_param(
  const clang::CXXConstructorDecl &cxxcd,
  code_typet::argumentt &param)
{
  param.type() = bool_typet();

  locationt location_begin;
  get_location_from_decl(cxxcd, location_begin);

  std::string id;
  std::string name;
  get_decl_name(cxxcd, name, id);

  name = "__is_complete";
  id += name;

  param.cmt_base_name(name);
  param.cmt_identifier(id);

  // If the constructor is not defined we still need the parameter in the type
  // (so call sites stay arity-consistent), but no symbol is required as the
  // body -- and thus the guard reading it -- is never generated.
  if (!cxxcd.isDefined())
    return false;

  symbolt param_symbol;
  get_default_symbol(
    param_symbol,
    get_modulename_from_path(location_begin.file().as_string()),
    param.type(),
    name,
    id,
    location_begin);

  param_symbol.lvalue = true;
  param_symbol.is_parameter = true;
  param_symbol.file_local = true;

  context.move_symbol_to_context(param_symbol);
  return false;
}

bool clang_cpp_convertert::get_function_params(
  const clang::FunctionDecl &fd,
  code_typet::argumentst &params)
{
  // On C++, all methods have an implicit reference to the
  // class of the object
  const clang::CXXMethodDecl &cxxmd =
    static_cast<const clang::CXXMethodDecl &>(fd);

  // If it's a C-style function, fallback to C mode.
  // Static methods don't have the this arg and can be handled as
  // C functions.  C++23 explicit object member functions (deducing this,
  //
  //   int g(this S const& self);
  //
  // [dcl.fct]/p6, N4861) likewise have no implicit this: the object
  // expression is the first regular parameter, so route them through the
  // same path.
  if (
    !fd.isCXXClassMember() || cxxmd.isStatic() ||
    cxxmd.isExplicitObjectMemberFunction())
    return clang_c_convertert::get_function_params(fd, params);

  // Add this pointer to first arg
  if (get_function_this_pointer_param(cxxmd, params))
    return true;

  // Constructors of classes with virtual bases carry a trailing
  // `__is_complete` flag (Itanium C1/C2 split); reserve a slot for it.
  const auto *cxxcd = llvm::dyn_cast<clang::CXXConstructorDecl>(&fd);
  const bool needs_is_complete = cxxcd && ctor_needs_is_complete_param(*cxxcd);

  // reserve space for `this' pointer, params and (optionally) `__is_complete'
  params.resize(1 + fd.parameters().size() + (needs_is_complete ? 1 : 0));

  // TODO: replace the loop with get_function_params
  // Parse other args
  for (std::size_t i = 0; i < fd.parameters().size(); ++i)
  {
    const clang::ParmVarDecl &pd = *fd.parameters()[i];

    code_typet::argumentt param;
    if (get_function_param(pd, param))
      return true;

    // All args are added shifted by one position, because
    // of the this pointer (first arg)
    params[i + 1].swap(param);
  }

  // Append `__is_complete' as the last parameter so the constructor body can
  // gate virtual-base initialisation on it.
  if (needs_is_complete)
  {
    code_typet::argumentt is_complete_param;
    if (get_cxx_constructor_is_complete_param(*cxxcd, is_complete_param))
      return true;
    params.back().swap(is_complete_param);
  }

  return false;
}

void clang_cpp_convertert::name_param_and_continue(
  const clang::ParmVarDecl &pd,
  std::string &id,
  std::string &name,
  exprt &param)
{
  /*
   * A C++ function may contain unnamed function parameter(s).
   * The base method of clang_c_converter doesn't care about
   * unnamed function parameter. But we need to deal with it here
   * because the unnamed function parameter may be used in a function's body.
   * e.g. unnamed const ref in class' defaulted copy constructor
   *      implicitly added by the complier
   *
   * We need to:
   *  1. Name it (done in this function)
   *  2. fill the param
   *     (done as part of the clang_c_converter's get_function_param flow)
   *  3. add a symbol for it
   *     (done as part of the clang_c_converter's get_function_param flow)
   */
  assert(id.empty() && name.empty());

  const clang::DeclContext *dcxt = pd.getParentFunctionOrMethod();
  /* Every implicit or explicitly-defaulted function gets a compiler-synthesised
   * body that refers to its parameter, so the parameter needs a name even
   * though the declaration leaves it unnamed. Testing isImplicit() alone left
   * `= default` assignment and comparison operators — which are defaulted but
   * not implicit — with an unnamed parameter, so their synthesised body read
   * from an unbound operand (github #4377). Matching CXXMethodDecl alone left
   * the same hole for a defaulted comparison declared as a friend, which is a
   * plain FunctionDecl taking both operands as parameters (github #6578).
   * A function also destroys a class it takes by value, named or not. */
  const auto *fd = llvm::dyn_cast_or_null<clang::FunctionDecl>(dcxt);
  if (
    !fd ||
    !(fd->isImplicit() || fd->isDefaulted() ||
      pd.getType().isDestructedType() == clang::QualType::DK_cxx_destructor))
    return;

  get_decl_name(*fd, name, id);

  // name would be just `ref` and id would be "<cpyctor_id>::ref"
  name = name + "::" + constref_suffix;
  id = id + "::" + constref_suffix;

  /* A defaulted friend comparison takes two unnamed parameters, which the
   * suffix above would give the same symbol; disambiguate by position, as the
   * named-parameter path in get_decl_name already does. */
  if (fd->getNumParams() > 1)
  {
    const std::string index_suffix =
      "::" + std::to_string(pd.getFunctionScopeIndex());
    name += index_suffix;
    id += index_suffix;
  }

  // sync param name
  param.cmt_base_name(name);
  param.identifier(id);
  param.name(name);
}

template <typename SpecializationDecl>
bool clang_cpp_convertert::get_template_decl_specialization(
  const SpecializationDecl *D,
  bool DumpExplicitInst,
  exprt &new_expr)
{
  for (auto const *redecl_with_bad_type : D->redecls())
  {
    auto *redecl = llvm::dyn_cast<SpecializationDecl>(redecl_with_bad_type);
    if (!redecl)
    {
      assert(
        llvm::isa<clang::CXXRecordDecl>(redecl_with_bad_type) &&
        "expected an injected-class-name");
      continue;
    }

    switch (redecl->getTemplateSpecializationKind())
    {
    case clang::TSK_ExplicitInstantiationDeclaration:
    case clang::TSK_ExplicitInstantiationDefinition:
    case clang::TSK_ExplicitSpecialization:
      if (!DumpExplicitInst)
        break;
      // Fall through.
    case clang::TSK_Undeclared:
    case clang::TSK_ImplicitInstantiation:
      if (get_decl(*redecl, new_expr))
        return true;
      break;
    }
  }

  return false;
}

template <typename TemplateDecl>
bool clang_cpp_convertert::get_template_decl(
  const TemplateDecl &D,
  bool DumpExplicitInst,
  exprt &new_expr)
{
  for (auto *Child : D->specializations())
    if (get_template_decl_specialization(Child, DumpExplicitInst, new_expr))
      return true;

  return false;
}

bool clang_cpp_convertert::get_decl_ref(
  const clang::Decl &decl,
  exprt &new_expr)
{
  if (is_lambda())
  {
    std::size_t address =
      reinterpret_cast<std::size_t>(current_functionDecl->getFirstDecl());
    // Replace decl in the lambda operator with FieldDecl
    // x = 1 convert into this->_x = 1;
    if (auto it = cap_map.find(address); it != cap_map.end())
      if (
        auto it1 =
          it->second.first.find(llvm::dyn_cast<CAPTURE_VARIABLE_TYPE>(&decl));
        it1 != it->second.first.end())
      {
        typet t;
        if (get_type(it1->first->getType(), t))
          return true;

        if (get_decl(*it1->second, new_expr))
          return true;
        build_member_from_component(*current_functionDecl, new_expr);

        gen_typecast(ns, new_expr, t);
        return false;
      }
  }
  std::string name;
  std::string id;
  typet type;
  /**
   * References are modeled as pointers in ESBMC.
   * Normally, when getting a reference, we should therefore dereference it.
   * However, when a reference type variable is initialized in a (member
   * initializer) constructor call, we should not dereference it, because the
   * reference/pointer is _not_ yet initialized. See test case "RefMemberInit".
   */
  bool should_dereference = !new_expr.get_bool("#member_init");

  switch (decl.getKind())
  {
  // C++17 structured binding: each name resolves to a sub-expression of
  // the holder, e.g. `__decomp.first`, so references substitute directly.
  case clang::Decl::Binding:
  {
    const auto &bd = static_cast<const clang::BindingDecl &>(decl);
    // Tuple-like case ([dcl.struct.bind]/4): clang synthesises a holding
    // variable initialised to get<i>(e) and getBinding() refers to it. That
    // holding var is never emitted, so resolve directly to its initializer
    // (the get<i>(e) call) — mirroring how the array/member cases substitute
    // the holder sub-expression. Re-evaluating get<i>(e) is side-effect free
    // and yields an lvalue into the holder, so reads and writes are correct.
    if (const clang::VarDecl *hv = bd.getHoldingVar())
      if (const clang::Expr *init = hv->getInit())
        return get_expr(*init, new_expr);
    if (const clang::Expr *e = bd.getBinding())
      return get_expr(*e, new_expr);
    break;
  }

  case clang::Decl::ParmVar:
  {
    // first follow the base conversion flow to fill new_expr
    if (clang_c_convertert::get_decl_ref(decl, new_expr))
      return true;

    const auto *param = llvm::dyn_cast<const clang::ParmVarDecl>(&decl);
    assert(param);

    get_decl_name(*param, name, id);

    if (id.empty() && name.empty())
      name_param_and_continue(*param, id, name, new_expr);

    if (is_lvalue_or_rvalue_reference(new_expr.type()) && should_dereference)
    {
      new_expr = dereference_exprt(new_expr, new_expr.type());
      new_expr.set("#implicit", true);
    }

    break;
  }
  case clang::Decl::CXXConstructor:
    return get_ctor_dtor_ref(
      static_cast<const clang::CXXMethodDecl &>(decl), new_expr);

  default:
  {
    if (clang_c_convertert::get_decl_ref(decl, new_expr))
      return true;

    if (is_lvalue_or_rvalue_reference(new_expr.type()) && should_dereference)
    {
      new_expr = dereference_exprt(new_expr, new_expr.type());
      new_expr.set("#implicit", true);
    }

    break;
  }
  }

  return false;
}

bool clang_cpp_convertert::get_ctor_dtor_ref(
  const clang::CXXMethodDecl &md,
  exprt &new_expr)
{
  std::string name;
  std::string id;
  get_decl_name(md, name, id);

  code_typet type;
  if (get_function_signature(md, type))
    return true;

  // annotate return type - will be used to adjust the initiliazer or
  // decl-derived stmt
  annotate_ctor_dtor_rtn_type(md, type.return_type());

  new_expr = exprt("symbol", type);
  new_expr.identifier(id);
  new_expr.name(name);
  return false;
}

bool clang_cpp_convertert::annotate_class_field(
  const clang::FieldDecl &field,
  const struct_union_typet &type,
  struct_typet::componentt &comp)
{
  // A field of a tagless class type has no parent to attach it to.
  if (type.tag().empty())
  {
    log_error("Goto empty tag in parent class type in {}", __func__);
    return true;
  }

  // set access in component
  if (annotate_class_field_access(field, comp))
  {
    log_error("Failed to annotate class field access in {}", __func__);
    return true;
  }

  return false;
}

bool clang_cpp_convertert::annotate_class_field_access(
  const clang::FieldDecl &field,
  struct_typet::componentt &comp)
{
  std::string access;
  if (get_access_from_decl(field, access))
    return true;

  // annotate access in component
  comp.set_access(access);
  return false;
}

bool clang_cpp_convertert::get_access_from_decl(
  const clang::Decl &decl,
  std::string &access)
{
  switch (decl.getAccess())
  {
  case clang::AS_public:
  {
    access = "public";
    break;
  }
  case clang::AS_private:
  {
    access = "private";
    break;
  }
  case clang::AS_protected:
  {
    access = "protected";
    break;
  }
  default:
  {
    log_error("Unknown specifier returned from clang in {}", __func__);
    return true;
  }
  }

  return false;
}

bool clang_cpp_convertert::annotate_class_method(
  const clang::CXXMethodDecl &cxxmdd,
  exprt &new_expr)
{
  code_typet &component_type = to_code_type(new_expr.type());
  /*
   * The order of annotations matters.
   */
  // The multi-TU vptr-init fallback below needs the class id; derive it via
  // get_decl_name so it matches the record's symbol id exactly (Clang 22+
  // prepends the kind name; older versions don't).
  std::string parent_class_name;
  std::string parent_class_id;
  get_decl_name(*cxxmdd.getParent(), parent_class_name, parent_class_id);

  // annotate ctor and dtor
  if (is_ConstructorOrDestructor(cxxmdd))
  {
    // annotate ctor and dtor return type
    annotate_ctor_dtor_rtn_type(cxxmdd, component_type.return_type());
    annotate_implicit_copy_move_ctor_union(
      cxxmdd, component_type.return_type());

    /*
     * We also have a `component` in class type representing the ctor/dtor.
     * Need to sync the type of this function symbol and its corresponding type
     * of the component inside the class' symbol: the adjuster reads the return
     * type back to tell a ctor from a dtor.
     * So let's do the sync before adding more annotations.
     */
    symbolt *fd_symb = get_fd_symbol(cxxmdd);
    if (fd_symb)
    {
      fd_symb->set_type(migrate_type(component_type));
      /*
       * We indicate the need for vptr initializations in the ctor/dtor;
       * they are added in the adjuster.
       *
       * `has_vptr_component` is only set while the enclosing class is being
       * converted, so it is stale (false) when a ctor/dtor body is converted
       * in a different translation unit than the one that first set up the
       * class' vtable — the vptr init would then be dropped and virtual calls
       * during construction/destruction would find no target (multi-TU
       * polymorphic classes). Fall back to inspecting the already-built class
       * symbol for a vtable-pointer component, exactly as the adjuster does.
       */
      bool needs_vptr_init = has_vptr_component;
      if (!needs_vptr_init)
      {
        const symbolt *class_symb = context.find_symbol(parent_class_id);
        if (class_symb && class_symb->get_type().is_struct())
          for (const auto &c :
               to_struct_type(class_symb->get_type()).components())
            if (c.get_bool("is_vtptr"))
            {
              needs_vptr_init = true;
              break;
            }
      }
      {
        exprt v = fd_symb->get_value();
        v.need_vptr_init(needs_vptr_init);
        fd_symb->set_value(std::move(v));
      }
    }
  }

  // annotate name
  std::string method_id;
  std::string method_name;
  get_decl_name(cxxmdd, method_name, method_id);
  new_expr.name(method_id);

  // annotate access
  std::string access;
  if (get_access_from_decl(cxxmdd, access))
    return true;
  new_expr.set("access", access);

  // annotate base name
  new_expr.base_name(method_id);

  // annotate pretty name
  new_expr.pretty_name(method_name);

  // annotate inline
  new_expr.set("is_inlined", cxxmdd.isInlined());

  // annotate location
  locationt location_begin;
  get_location_from_decl(cxxmdd, location_begin);
  new_expr.location() = std::move(location_begin);

  // We need to add a non-static method as a `component` to class symbol's type
  // remove "statement: skip" otherwise it won't be added
  if ((!cxxmdd.isStatic()) && (to_code(new_expr).statement() == "skip"))
    to_code(new_expr).remove("statement");
  return false;
}

bool clang_cpp_convertert::get_member_expr(
  const clang::MemberExpr &memb,
  exprt &new_expr)
{
  if (perform_virtual_dispatch(memb))
    return get_vft_binding_expr(memb, new_expr);

  // Lazy-register a body-less symbol for member calls whose enclosing
  // class was already completed by an earlier translation unit. Without
  // this, a template method first instantiated in *this* TU (e.g.
  // `std::vector<bool>::resize` first used in Solver.cpp after the class
  // was completed while parsing lista7paa.cpp) would never be added to
  // the context, and `adjust_cpp_member` would later fail to resolve it
  // (issue #4416). The signature is enough: the body-less stub is sound
  // because symex falls back to nondet for the return and havocs pointer
  // args at call sites with `body_available=false`. Constructors
  // are unreached here (CXXConstructExpr path); destructors and lambda
  // `operator()` go through this branch and are handled identically.
  // See also `get_method` for the canonical full-body version.
  if (
    const auto *md = llvm::dyn_cast<clang::CXXMethodDecl>(memb.getMemberDecl()))
  {
    const symbolt *symbol;
    if (get_method_declaration(*md, symbol))
      return true;
  }

  return clang_c_convertert::get_member_expr(memb, new_expr);
}

void clang_cpp_convertert::gen_typecast_base_ctor_call(
  const exprt &callee_decl,
  side_effect_expr_function_callt &call,
  exprt &initializer)
{
  // sanity checks
  assert(!initializer.derived_this_arg().empty());
  assert(initializer.base_ctor_derived());

  // get base ctor this type
  const code_typet &base_ctor_code_type = to_code_type(callee_decl.type());
  const code_typet::argumentst &base_ctor_arguments =
    base_ctor_code_type.arguments();
  // at least one argument representing `this` in base class ctor
  assert(!base_ctor_arguments.empty());
  // Get the type of base `this` represented by the base class ctor
  const typet base_ctor_this_type = base_ctor_arguments.at(0).type();

  // get derived class ctor implicit this
  symbolt *s = context.find_symbol(initializer.derived_this_arg());
  const symbolt &this_symbol = *s;
  assert(s);
  exprt implicit_this_symb = symbol_expr(this_symbol);

  // Route `this` through the nested base subobject: &this->@base@<id>, so the
  // base ctor operates on its own subobject (sound structural access, not a
  // byte offset). See #1866.
  const irep_idt &base_comp = initializer.get("#base_subobject");
  bool routed = false;
  if (!base_comp.empty() && implicit_this_symb.type().is_pointer())
  {
    // Only when the derived actually carries the nested subobject; a
    // hierarchy with a virtual base keeps the legacy flattened layout.
    const typet derived_struct = ns.follow(implicit_this_symb.type().subtype());
    if (
      derived_struct.is_struct() &&
      to_struct_type(derived_struct).has_component(base_comp))
    {
      // dereference_exprt(op, tp) types the node tp.subtype(): tp is the
      // pointer, not the pointee.
      dereference_exprt deref(implicit_this_symb, implicit_this_symb.type());
      member_exprt m(deref, base_comp, base_ctor_this_type.subtype());
      implicit_this_symb = address_of_exprt(m);
      routed = true;
    }
  }

  // Flattened layout: the base still sits at a displacement inside the
  // derived object, so a plain cast hands the base ctor the derived object's
  // leading storage (#7025). Mark it for
  // clang_c_adjust::adjust_derived_to_base, which resolves the displacement
  // once the layout is padded.
  if (!routed && base_ctor_this_type.subtype().id() == "symbol")
    implicit_this_symb.set(
      "#derived_to_base", base_ctor_this_type.subtype().identifier());

  // generate the type casting expr and push it to callee's arguments
  gen_typecast(ns, implicit_this_symb, base_ctor_this_type);
  call.arguments().push_back(implicit_this_symb);

  // Mark this as a base-subobject constructor call so gen_vptr_initializations
  // can insert the vptr assignments *after* all base ctors run but *before*
  // the derived class's own member initializers and constructor body
  // (Itanium ABI / C++ [class.cdtor]).
  call.set("#is_base_ctor_call", true);
}

bool clang_cpp_convertert::need_new_object(
  const clang::Stmt *parentStmt,
  const clang::CXXConstructExpr &call)
{
  /*
   * We only need to build the new_object if:
   *  1. we are dealing with new operator
   *  2. we are binding a temporary
   */
  if (parentStmt)
  {
    switch (parentStmt->getStmtClass())
    {
    case clang::Stmt::CXXNewExprClass:
    case clang::Stmt::CXXBindTemporaryExprClass:
      return true;
    default:
    {
      /*
       * A POD temporary is bound to a CXXBindTemporaryExprClass node.
       * But we still need to build a new_object in this case.
       */
      if (call.getStmtClass() == clang::Stmt::CXXTemporaryObjectExprClass)
        return true;
    }
    }
  }

  return false;
}

symbolt *clang_cpp_convertert::get_fd_symbol(const clang::FunctionDecl &fd)
{
  std::string id;
  std::string name;
  get_decl_name(fd, name, id);
  // if not found, nullptr is returned
  return context.find_symbol(id);
}

bool clang_cpp_convertert::get_base_map(
  const clang::CXXRecordDecl &cxxrd,
  base_map &map)
{
  /*
   * This function gets all the base classes from which we need to get the
   * components/methods
   */
  for (const clang::CXXBaseSpecifier &base : cxxrd.bases())
  {
    // The base class is always a CXXRecordDecl
    const clang::CXXRecordDecl &base_cxxrd =
      *base.getType().getTypePtr()->getAsCXXRecordDecl();

    if (get_struct_union_class(base_cxxrd))
      return true;

    // recursively get more bases for this `base`
    if (
      (base_cxxrd.bases_begin() != base_cxxrd.bases_end()) &&
      get_base_map(base_cxxrd, map))
      return true;

    // get base class id
    std::string class_id;
    std::string class_name;
    get_decl_name(base_cxxrd, class_name, class_id);

    // avoid adding the same base, e.g. in case of diamond problem; keep
    // declaration order so the flattened layout matches the ABI base order
    if (std::any_of(map.begin(), map.end(), [&](const auto &e) {
          return e.first == class_id;
        }))
      continue;

    map.emplace_back(class_id, &base_cxxrd);
  }

  return false;
}

void clang_cpp_convertert::get_base_components_methods(
  base_map &map,
  struct_union_typet &type,
  bool has_virtual_bases,
  const clang::CXXRecordDecl &cxxrd)
{
  irept::subt &base_ids = type.add("bases").get_sub();
  const bool flatten_virtual_bases = flattens_virtual_bases(has_virtual_bases);
  for (const auto &base : map)
  {
    std::string class_id = base.first;

    // get base class symbol
    symbolt *s = context.find_symbol(class_id);
    assert(s);
    base_ids.emplace_back(s->id);

    const struct_typet &base_type = to_struct_type(s->get_type());

    if (flatten_virtual_bases)
    {
      // Legacy flattened layout. A shared virtual base must appear exactly
      // once in the most-derived object, which per-path nested subobjects
      // cannot express yet; keep the whole hierarchy flat so virtual
      // inheritance behaves exactly as before (P5). See #1866, #3894.
      for (auto component : base_type.components())
      {
        // The base's own ancestors are already flattened through base_map; a
        // nested copy would shift every later member away from the offsets
        // the base's constructor writes to.
        if (component.get_bool("is_base_subobject"))
          continue;
        component.set("from_base", true);
        // Which class actually declared this member. is_duplicate_component
        // merges by name alone, so two bases with a same-named member share
        // one slot; the owner is what lets a later base->derived displacement
        // tell its own storage from the slot it was merged into (#7025).
        if (component.get("#base_owner").empty())
          component.set("#base_owner", class_id);
        if (!is_duplicate_component(component, type))
          to_struct_type(type).components().push_back(component);
      }
    }

    // Methods stay flattened as metadata (they carry their own class `this`);
    // resolution goes through the base method symbol plus the receiver cast.
    const struct_typet::componentst &methods = base_type.methods();
    for (auto method : methods)
    {
      // TODO: tweak access specifier
      method.set("from_base", true);
      if (!is_duplicate_method(method, type))
        to_struct_type(type).methods().push_back(method);
    }
  }

  if (flatten_virtual_bases)
    return;

  // Nested base subobjects: one "@base@<class_id>" component per *direct*
  // base only. Each base's own struct already nests its own bases, so walking
  // the transitive base_map here would duplicate an ancestor's storage (e.g.
  // C : B, B : A would give C both @base@A and @base@B, the latter already
  // containing @base@A). Inherited member access, upcasts and base ctor/dtor
  // `this` are routed structurally through these components, which is sound in
  // ESBMC's dereference model -- unlike the byte-offset flattening it
  // replaces. See #1866, #3894 and
  // docs/design/cpp-multiple-inheritance-subobjects.md.
  for (const clang::CXXBaseSpecifier &base_spec : cxxrd.bases())
  {
    // A virtual base is stored once, by the vbase components added below.
    if (base_spec.isVirtual())
      continue;

    const clang::CXXRecordDecl *base_rd =
      base_spec.getType()->getAsCXXRecordDecl();
    if (!base_rd)
      continue;

    std::string base_name;
    std::string base_id;
    get_decl_name(*base_rd, base_name, base_id);
    const symbolt *s = context.find_symbol(base_id);
    if (!s)
      continue;

    struct_typet::componentt base_comp;
    const std::string comp_name = base_subobject_name(base_id);
    base_comp.set_name(comp_name);
    base_comp.set_base_name(comp_name);
    base_comp.set_pretty_name(comp_name);
    base_comp.type() = symbol_typet(s->id);
    base_comp.set("from_base", true);
    base_comp.set("is_base_subobject", true);
    if (!is_duplicate_component(base_comp, type))
      to_struct_type(type).components().push_back(base_comp);
  }

  add_vbase_components(cxxrd, type);
}

// One storage component and one offset component per virtual base in the
// closure, so a complete object holds each virtual base once.
void clang_cpp_convertert::add_vbase_components(
  const clang::CXXRecordDecl &cxxrd,
  struct_union_typet &type)
{
  for (const clang::CXXBaseSpecifier &vbase_spec : cxxrd.vbases())
  {
    const clang::CXXRecordDecl *vbase_rd =
      vbase_spec.getType()->getAsCXXRecordDecl();
    if (!vbase_rd)
      continue;

    std::string vbase_name;
    std::string vbase_id;
    get_decl_name(*vbase_rd, vbase_name, vbase_id);
    const symbolt *s = context.find_symbol(vbase_id);
    if (!s)
      continue;

    struct_typet::componentt storage;
    const std::string storage_name = vbase_storage_name(vbase_id);
    storage.set_name(storage_name);
    storage.set_base_name(storage_name);
    storage.set_pretty_name(storage_name);
    storage.type() = symbol_typet(s->id);
    storage.set("from_base", true);
    storage.set("is_vbase_storage", true);

    struct_typet::componentt offset;
    const std::string offset_name = vbase_offset_name(vbase_id);
    offset.set_name(offset_name);
    offset.set_base_name(offset_name);
    offset.set_pretty_name(offset_name);
    offset.type() = signed_size_type();
    offset.set("from_base", true);
    offset.set("is_vbase_offset", true);

    to_struct_type(type).components().push_back(offset);
    to_struct_type(type).components().push_back(storage);
  }
}

bool clang_cpp_convertert::is_duplicate_component(
  const struct_typet::componentt &component,
  const struct_union_typet &type)
{
  return to_struct_type(type).has_component(component.name());
}

bool clang_cpp_convertert::is_duplicate_method(
  const struct_typet::componentt &method,
  const struct_union_typet &type)
{
  const struct_typet &stype = to_struct_type(type);
  const struct_typet::componentst &methods = stype.methods();
  for (const auto &existing_method : methods)
  {
    if (method.name() == existing_method.name())
      return true;
  }
  return false;
}

void clang_cpp_convertert::annotate_implicit_copy_move_ctor_union(
  const clang::CXXMethodDecl &cxxmdd,
  typet &ctor_return_type)
{
  if (
    is_copy_or_move_ctor(cxxmdd) && cxxmdd.isImplicit() &&
    cxxmdd.getParent()->isUnion())
    ctor_return_type.set("#implicit_union_copy_move_constructor", true);
}

bool clang_cpp_convertert::is_copy_or_move_ctor(const clang::DeclContext &dcxt)
{
  if (const auto *ctor = llvm::dyn_cast<clang::CXXConstructorDecl>(&dcxt))
    return ctor->isCopyOrMoveConstructor();

  return false;
}

void clang_cpp_convertert::annotate_ctor_dtor_rtn_type(
  const clang::CXXMethodDecl &cxxmdd,
  typet &rtn_type)
{
  std::string mark_rtn = (cxxmdd.getKind() == clang::Decl::CXXDestructor)
                           ? "destructor"
                           : "constructor";
  typet tmp_rtn_type(mark_rtn);
  rtn_type = std::move(tmp_rtn_type);
}

bool clang_cpp_convertert::is_aggregate_type(const clang::QualType &q_type)
{
  const clang::Type &the_type = *q_type.getTypePtrOrNull();
  switch (the_type.getTypeClass())
  {
  case clang::Type::ConstantArray:
  case clang::Type::VariableArray:
  {
    const clang::ArrayType &aryType =
      static_cast<const clang::ArrayType &>(the_type);

    return aryType.isAggregateType();
  }
#if CLANG_VERSION_MAJOR < 22 // Elaborated types are now transparent
  case clang::Type::Elaborated:
  {
    const clang::ElaboratedType &et =
      static_cast<const clang::ElaboratedType &>(the_type);
    return (is_aggregate_type(et.getNamedType()));
  }
#endif
  case clang::Type::Record:
  {
    const clang::RecordDecl &rd =
      *(static_cast<const clang::RecordType &>(the_type)).getDecl();
    if (
      const clang::CXXRecordDecl *cxxrd =
        llvm::dyn_cast<clang::CXXRecordDecl>(&rd))
      return cxxrd->isPOD();

    return false;
  }
  default:
    return false;
  }

  return false;
}

bool clang_cpp_convertert::is_CopyOrMoveOperator(const clang::CXXMethodDecl &md)
{
  return md.isCopyAssignmentOperator() || md.isMoveAssignmentOperator();
}

bool clang_cpp_convertert::is_ConstructorOrDestructor(
  const clang::CXXMethodDecl &md)
{
  return md.getKind() == clang::Decl::CXXConstructor ||
         md.getKind() == clang::Decl::CXXDestructor;
}

/* [dcl.init]/17.6.1: a class-typed conditional is a prvalue, and the target is
 * initialised directly from it -- one object, one destructor. Lowering it as an
 * if_exprt instead materialises a temporary per branch plus a result temporary
 * and copies between them with a plain assignment, so no copy/move constructor
 * runs and every one of those temporaries is destroyed, including the branch
 * that was not taken. Emit a single temporary_object whose initializer
 * branches, so replace_new_object points both constructors at the same object
 * -- the same elision the MaterializeTemporaryExpr arm above performs one level
 * down.
 *
 * Only the shape where both branches are constructor temporaries is rewritten;
 * anything else (an lvalue operand, a non-constructor temporary) keeps the
 * existing lowering, where a copy is genuinely required. */
static bool is_constructor_temporary(const exprt &e)
{
  return e.id() == "sideeffect" && e.statement() == "temporary_object" &&
         e.initializer().is_not_nil();
}

/* Before C++17 each branch is an elidable copy of its prvalue, bound as a
 * temporary; the copy is elided as in elided_copy_source. */
static const clang::Expr &conditional_branch_source(const clang::Expr &branch)
{
  const clang::Expr *e = branch.IgnoreParens();
  if (const auto *bind = llvm::dyn_cast<clang::CXXBindTemporaryExpr>(e))
    e = bind->getSubExpr();
  const clang::Expr *source = peel_elided_copy(e);
  return source ? *source->IgnoreParens() : *branch.IgnoreParens();
}

bool clang_cpp_convertert::get_conditional_class_prvalue(
  const clang::ConditionalOperator &ternary,
  exprt &new_expr,
  bool &elided)
{
  elided = false;

  if (!ternary.getType()->isRecordType() || ternary.isLValue())
    return false;

  exprt cond;
  if (get_expr(*ternary.getCond(), cond))
    return true;

  exprt then;
  if (get_expr(conditional_branch_source(*ternary.getTrueExpr()), then))
    return true;

  exprt else_expr;
  if (get_expr(conditional_branch_source(*ternary.getFalseExpr()), else_expr))
    return true;

  if (!is_constructor_temporary(then) || !is_constructor_temporary(else_expr))
    return false;

  typet t;
  if (get_type(ternary.getType(), t))
    return true;

  gen_typecast_bool(ns, cond);

  code_ifthenelset ite;
  ite.cond() = std::move(cond);
  ite.then_case() = to_code(static_cast<const exprt &>(then.initializer()));
  ite.else_case() =
    to_code(static_cast<const exprt &>(else_expr.initializer()));

  side_effect_exprt tmp_obj("temporary_object", t);
  tmp_obj.initializer(ite);

  new_expr = std::move(tmp_obj);
  elided = true;
  return false;
}

// An array placement new constructs its elements at the given address:
// ::operator new[](size_t, void *) adds no array overhead (CWG2382).
//
// A program may replace ::operator new, and a class may supply its own
// ([basic.stc.dynamic.allocation], [expr.new]/9). The built-in cpp_new
// conjures a fresh object and never calls it, so ESBMC verifies a
// different program: two allocations from a pool allocator that alias
// are modelled as distinct objects, hiding real bugs (github #6494).
// Record the resolved function for goto-conversion to call instead.
// The plain (size) form, the aligned form and the user-placement forms are
// routed, with the alignment and then the placement arguments ([expr.new]/16);
// an allocation function without a body in this TU has nothing to call.
bool clang_cpp_convertert::get_new_storage(
  const clang::CXXNewExpr &ne,
  exprt &new_expr)
{
  const clang::FunctionDecl *op_new = ne.getOperatorNew();
  if (op_new && op_new->isReservedGlobalPlacementOperator())
  {
    exprt place;
    if (get_expr(*ne.getPlacementArg(0), place))
      return true;
    new_expr.add("placement") = place;
    return false;
  }

  const unsigned implicit_params = ne.passAlignment() ? 2 : 1;
  if (
    !op_new || !op_new->isDefined() ||
    op_new->getNumParams() != implicit_params + ne.getNumPlacementArgs())
    return false;

  exprt alloc_function;
  if (get_decl_ref(*op_new, alloc_function))
    return true;
  new_expr.add("alloc_function") = alloc_function;

  exprt alloc_arguments("arguments");
  if (ne.passAlignment())
  {
    exprt align;
    if (get_align_val(ne.getAllocatedType(), *op_new->getParamDecl(1), align))
      return true;
    alloc_arguments.move_to_operands(align);
  }
  for (const clang::Expr *arg : ne.placement_arguments())
  {
    exprt a;
    if (get_expr(*arg, a))
      return true;
    alloc_arguments.move_to_operands(a);
  }
  if (alloc_arguments.has_operands())
    new_expr.add("alloc_arguments") = alloc_arguments;
  return false;
}

// Mirror of the allocation side: a replaced operator delete has to be called,
// or state it maintains is never updated and correct programs are reported as
// failing (github #6494).
bool clang_cpp_convertert::get_dealloc_function(
  const clang::CXXDeleteExpr &de,
  exprt &new_expr)
{
  const clang::FunctionDecl *op_del = resolve_deallocation_function(
    de.getOperatorDelete(), de.isArrayFormAsWritten());
  if (!op_del)
    return false;

  exprt dealloc_function;
  if (get_decl_ref(*op_del, dealloc_function))
    return true;
  new_expr.add("dealloc_function") = dealloc_function;

  if (is_aligned_deallocation(*op_del))
  {
    exprt align;
    if (
      get_align_val(
        ASTContext->getBaseElementType(de.getDestroyedType()),
        *op_del->getParamDecl(op_del->getNumParams() - 1),
        align))
      return true;
    new_expr.add("dealloc_alignment") = align;
  }
  return false;
}

// The std::align_val_t argument clang's codegen passes for a type
// ([expr.new]/16, [expr.delete]/10).
bool clang_cpp_convertert::get_align_val(
  const clang::QualType &type,
  const clang::ParmVarDecl &param,
  exprt &align)
{
  typet t;
  if (get_type(param.getType(), t))
    return true;
  align = typecast_exprt(
    from_integer(
      ASTContext->getTypeAlignInChars(type).getQuantity(), size_type()),
    t);
  return false;
}

bool clang_cpp_convertert::get_array_init_loop(
  const clang::ArrayInitLoopExpr &loop,
  exprt &new_expr)
{
  exprt common;
  if (get_expr(*loop.getCommonExpr(), common))
    return true;

  // An array element is itself copied by a loop, whose source depends on the
  // index of this one, so it must not be converted again inside that loop.
  array_init_sources[loop.getCommonExpr()] = common;
  const std::size_t outer_index = array_init_index;
  const std::size_t size = loop.getArraySize().getZExtValue();
  exprt inits("constant", common.type());

  for (array_init_index = 0; array_init_index < size; ++array_init_index)
  {
    exprt element;
    if (get_array_init_element(loop, common, element))
      return true;
    inits.move_to_operands(element);
  }

  array_init_index = outer_index;
  array_init_sources.erase(loop.getCommonExpr());
  new_expr = std::move(inits);
  return false;
}

bool clang_cpp_convertert::get_array_init_element(
  const clang::ArrayInitLoopExpr &loop,
  const exprt &common,
  exprt &new_expr)
{
  // A trivial constructor copies the representation and nothing else, so it
  // reads the element, as for a scalar.
  const auto *ctor = llvm::dyn_cast<clang::CXXConstructExpr>(
    loop.getSubExpr()->IgnoreImplicit());
  if (!ctor || !ctor->getConstructor()->isTrivial())
    return get_expr(*loop.getSubExpr(), new_expr);

  new_expr = index_exprt(
    common,
    from_integer(array_init_index, index_type()),
    common.type().subtype());
  return false;
}

bool clang_cpp_convertert::get_placement_new(
  const clang::CXXNewExpr &ne,
  const typet &t,
  const locationt &location,
  exprt &new_expr)
{
  exprt place;
  if (get_expr(*ne.getPlacementArg(0), place))
    return true;

  /* The address is used twice below, as the object and as the result, so a
   * side-effecting one (e.g. std::addressof(*it)) is evaluated once, before
   * the initializer ([expr.new]/19), into a local declared inside a statement
   * expression: every evaluation gets its own, in a constructor's
   * mem-initializer, under a label, or recursively. */
  exprt bound = nil_exprt();
  if (ne.getPlacementArg(0)->HasSideEffects(*ASTContext))
  {
    const std::string path = location.file().as_string();
    symbolt &tmp = anon_symbol.new_symbol(
      context,
      place.type(),
      path + ":" + location.get_line().as_string() + "$placement$");
    get_default_symbol(
      tmp,
      get_modulename_from_path(path),
      place.type(),
      tmp.name,
      tmp.id,
      location);
    tmp.file_local = true;

    code_declt decl(symbol_expr(tmp));
    decl.copy_to_operands(place);
    decl.location() = location;
    bound = std::move(decl);
    place = symbol_expr(tmp);
  }

  exprt tp("typecast", t);
  tp.copy_to_operands(place);
  new_expr = tp;

  // Default-initialising a non-class type performs no initialisation
  // ([dcl.init.general]), so clang attaches no initializer and there is
  // nothing to sequence: `new (p) int;` is just (int *)p. A comma with a
  // single operand would corrupt every downstream op1() access
  // (esbmc/esbmc#6184).
  if (ne.hasInitializer())
  {
    exprt comma("comma", t);
    exprt target("dereference", t.subtype());
    target.copy_to_operands(tp);

    exprt init;
    if (get_expr(*ne.getInitializer(), init))
      return true;

    if (
      init.id() == "sideeffect" && init.statement() == "temporary_object" &&
      static_cast<const exprt &>(init.initializer()).is_not_nil())
    {
      // A class-type initializer arrives as a temporary_object whose
      // initializer wraps the constructor call carrying an &new_object
      // placeholder (make_temporary): retarget the call at the placement
      // address and drop the temporary, so `this` is the placed object, not
      // a copied-from temp.
      exprt wrap = static_cast<const exprt &>(init.initializer());
      assert(wrap.is_code() && to_code(wrap).get_statement() == "expression");
      exprt call = wrap.op0();
      replace_new_object_with(target, call);
      comma.copy_to_operands(call);
    }
    else
    {
      side_effect_exprt assign("assign");
      assign.type() = t.subtype();
      assign.copy_to_operands(target, init);
      comma.copy_to_operands(assign);
    }
    comma.copy_to_operands(tp);
    new_expr = std::move(comma);
  }

  if (bound.is_not_nil())
  {
    code_expressiont value;
    value.op0() = new_expr;
    code_blockt block;
    block.move_to_operands(bound, value);
    side_effect_exprt stmt_expr("statement_expression", t);
    stmt_expr.move_to_operands(block);
    new_expr = std::move(stmt_expr);
  }
  return false;
}

bool clang_cpp_convertert::get_this(
  const clang::CXXThisExpr &this_expr,
  exprt &new_expr)
{
  if (names_aggregate(this_expr))
  {
    exprt object("new_object");
    if (
      get_type(
        this_expr.getType()->getPointeeType().getUnqualifiedType(),
        object.type()))
      return true;
    new_expr = address_of_exprt(object);
    return false;
  }

  std::size_t address =
    reinterpret_cast<std::size_t>(current_functionDecl->getFirstDecl());

  this_mapt::iterator it = this_map.find(address);
  if (it == this_map.end())
  {
    log_error(
      "Pointer `this' for method {} was not added to scope",
      clang_c_convertert::get_decl_name(*current_functionDecl));
    abort();
  }

  typet this_type;
  if (get_type(this_expr.getType(), this_type))
    return true;

  // In a lambda `CXXThisExpr` refers to the captured `this` pointer,
  // while the `this_map` refers to the `this` pointer of the lambda closure
  // type. This causes a mismatch, so ignore the type check in this case.
  assert(this_type == it->second.second || is_lambda());

  if (is_lambda())
  {
    if (auto it = cap_map.find(address); it != cap_map.end())
    {
      // Replace This pointer in the lambda operator
      assert(it->second.second);
      get_decl(*it->second.second, new_expr);
      build_member_from_component(*current_functionDecl, new_expr);
      // special case: gen address of when capturing *this
      if (!new_expr.type().is_pointer())
        new_expr = gen_address_of(new_expr);
    }
  }
  else
    new_expr = symbol_exprt(it->second.first, it->second.second);

  return false;
}

/// Whether @p e is the `this` of a default member initializer that an
/// aggregate initialization uses. It names the object being initialized, not
/// that of an enclosing method. A constructor that uses the initializer has a
/// `this` of its own for the object.
bool clang_cpp_convertert::names_aggregate(const clang::CXXThisExpr &e) const
{
  if (
    default_init_function.empty() ||
    default_init_function.back() != current_functionDecl)
    return false;

  const auto *ctor =
    llvm::dyn_cast_or_null<clang::CXXConstructorDecl>(current_functionDecl);
  return !ctor || !clang::declaresSameEntity(
                    e.getType()->getPointeeCXXRecordDecl(), ctor->getParent());
}

/// Whether @p e reads a member of the object of type @p t that it is part of
/// the initializer of.
static bool names_new_object(const exprt &e, const typet &t)
{
  if (e.id() == "new_object")
    return e.type() == t;
  return std::any_of(
    e.operands().begin(), e.operands().end(), [&t](const exprt &op) {
      return names_new_object(op, t);
    });
}

/// A default member initializer may use the members before its own, as in
/// `struct S { int a = 1; int b = a; }`. A struct literal has no object to read
/// them from, so assign the members of a temporary one after the other
/// ([dcl.init.aggr]/6).
bool clang_cpp_convertert::initialize_members_in_order(
  const clang::Expr &init,
  exprt &literal)
{
  if (!literal.is_struct())
    return false;

  typet type;
  if (get_type(init.getType().getUnqualifiedType(), type))
    return true;
  if (!names_new_object(literal, type))
    return false;

  exprt object("new_object", type);
  code_blockt block;
  const auto &members = to_struct_type(literal.type()).components();
  for (std::size_t i = 0; i < members.size(); i++)
  {
    member_exprt member(object, members[i].name(), members[i].type());
    member.set("#member_init", 1);
    side_effect_exprt assign("assign", members[i].type());
    assign.move_to_operands(member, literal.operands()[i]);
    code_expressiont statement(assign);
    statement.location() = literal.location();
    block.move_to_operands(statement);
  }

  side_effect_exprt temporary("temporary_object", type);
  temporary.initializer(block);
  literal.swap(temporary);
  return false;
}

void clang_cpp_convertert::make_temporary(exprt &expr)
{
  if (expr.statement() == "temporary_object")
    return;

  // make the temporary
  side_effect_exprt tmp_obj("temporary_object", expr.type());
  tmp_obj.location() = expr.location();
  if (!expr.get_bool("constructor"))
  {
    tmp_obj.move_to_operands(expr);
    expr.swap(tmp_obj);
    return;
  }

  codet code_expr("expression");
  code_expr.operands().push_back(expr);
  tmp_obj.initializer(code_expr);
  expr.swap(tmp_obj);
}
