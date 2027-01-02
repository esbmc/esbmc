#ifndef CLANG_C_FRONTEND_CLANG_C_CONVERT_H_
#define CLANG_C_FRONTEND_CLANG_C_CONVERT_H_

#define __STDC_LIMIT_MACROS
#define __STDC_FORMAT_MACROS

#include <util/base/filesystem.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_code.h>
#include <util/irep/std_types.h>
#include <util/symtab/symbol_generator.h>
#include <unordered_map>
#include <unordered_set>

// Forward dec, to avoid bringing in clang headers
namespace clang
{
class ASTUnit;
class ASTContext;
class SourceManager;
class FunctionDecl;
class Decl;
class DeclContext;
class LabelDecl;
class VarDecl;
class ParmVarDecl;
class RecordDecl;
class QualType;
class Type;
class BuiltinType;
class Stmt;
class BinaryOperator;
class CompoundAssignOperator;
class UnaryOperator;
class AtomicExpr;
class GCCAsmStmt;
class CallExpr;
class CastExpr;
class CXXBaseSpecifier;
class CXXRecordDecl;
class NamedDecl;
class PresumedLoc;
class SourceLocation;
class CharacterLiteral;
class StringLiteral;
class IntegerLiteral;
class FloatingLiteral;
class TagDecl;
class FieldDecl;
class ValueDecl;
class MemberExpr;
class EnumConstantDecl;
class APValue;
class AlignedAttr;
class InitListExpr;
class TemplateParamObjectDecl;
class Expr;
} // namespace clang

std::string
getFullyQualifiedName(const clang::QualType &, const clang::ASTContext &);

class clang_c_convertert
{
public:
  clang_c_convertert(
    contextt &_context,
    std::unique_ptr<clang::ASTUnit> &_AST,
    irep_idt _mode);
  virtual ~clang_c_convertert() = default;

  bool convert();

  /**
   * @brief Perform the typecast by creating a tmp variable on RHS
   *
   * The idea is to look for all components of the union and match
   * the type. If not found, throws an error
   *
   * @param ns Namespace for looking up the union components
   * @param dest RHS dest
   * @param type Union type
   */
  static void
  gen_typecast_to_union(const namespacet &ns, exprt &dest, const typet &type);

  static std::string get_decl_name(const clang::NamedDecl &nd);

protected:
  clang::ASTContext *ASTContext;
  contextt &context;
  namespacet ns;
  std::unique_ptr<clang::ASTUnit> &AST;
  irep_idt mode;
  symbol_generator anon_symbol;

  // set_location() cache. Profiling on ECA-style programs showed that every
  // exprt built during AST conversion gets its own freshly-allocated
  // locationt dt (4 named_sub entries: file/line/column/function). On a
  // 590 KB benchmark that was 168 MB / 2M detatches — 68% of peak heap.
  // Since consecutive AST nodes almost always share file+function (and
  // often line+column for compiler-generated decls), share the locationt
  // dt across calls when the source key matches.
  locationt last_loc;
  unsigned last_loc_line = 0;
  unsigned last_loc_column = 0;
  std::string last_loc_filename;
  std::string last_loc_function;
  bool last_loc_valid = false;

  // One shared irep per builtin kind; building a fresh type for every
  // builtin-typed AST node dominated conversion memory (#10190).
  std::unordered_map<unsigned, typet> builtin_types;

  // One shared column node per column value: a location's column changes from
  // one AST node to the next, so it cannot be shared with the previous one.
  std::unordered_map<unsigned, irept> column_nodes;

  // class symbol id prefix `tag-`
  std::string tag_prefix = "tag-";

  unsigned int current_scope_var_num;
  /**
   *  During get_expr(), which also transforms blocks/scopes, this represents
   *  the latest opened blocks from the top-level. A nullptr 'current_block'
   *  thus means file scope.
   */
  code_blockt *current_block;

  /** Set while converting a constructor's mem-initializers, which have no
   *  enclosing block but run per object, so a compound literal there is
   *  automatic, not static. */
  bool in_ctor_initializer = false;

  /** A block-scope VLA's size, bound to a local just before its declarator
   *  (C11 6.7.6.2p5, 6.7.8p3). Keyed by clang's size expression, which every
   *  expression typed by that declarator shares. */
  std::unordered_map<const clang::Expr *, exprt> vla_size_snapshots;

  /** A side-effecting initializer that clang gives every element of a GNU
   *  range designator (`[0 ... 3] = f()`), mapped to the local that holds its
   *  value once its first use has run it, nil before (#13727). */
  std::unordered_map<const clang::Expr *, exprt> range_init_values;

  bool snapshot_vla_sizes(const clang::Decl &decl, codet &dest);
  bool get_vla_size(const clang::Expr &size, exprt &new_expr);

  clang::SourceManager *sm;

  const clang::FunctionDecl *current_functionDecl;

  /** The catch parameter whose copy-initialisation is being converted. Clang
   *  gives that initialiser a sourceless OpaqueValueExpr for the exception
   *  object; it converts to this parameter, which remove_exceptions rebinds. */
  const exprt *catch_parameter = nullptr;

  /** Address-taken labels of the function being converted, in the order the
   *  addresses appear. A label has no storage, so `&&L` lowers to its 1-based
   *  position cast to a pointer and `goto *p` to an equality chain over those
   *  positions. Collected up front because a label's address may be taken
   *  after the indirect goto that jumps to it. A vector, not a map keyed on
   *  the decl: pointer order varies per run, and the chain it emits has to be
   *  reproducible (GCC computed goto, issue #4083). */
  std::vector<const clang::LabelDecl *> address_taken_labels;

  void collect_address_taken_labels(const clang::Stmt &body);

  virtual bool convert_top_level_decl();

  /**
   *  Since this class is inherited by clang-cpp-frontend,
   *  some get_* functions are made `virtual' to deal with clang CXX
   * declarations
   */
  virtual bool get_decl(const clang::Decl &decl, exprt &new_expr);

  virtual bool get_var(const clang::VarDecl &vd, exprt &new_expr);
  virtual const clang::Expr &elided_copy_source(const clang::Expr &init);
  bool has_dynamic_local_init(const clang::VarDecl &vd) const;
  void add_init_guard(const symbolt &var);
  bool add_cleanup(const clang::VarDecl &vd, const symbolt &var);
  bool get_static_var_init(
    const clang::VarDecl &vd,
    symbolt &symbol,
    const typet &t,
    const locationt &location_begin,
    exprt &new_expr);

  std::string header_internal_suffix(const clang::NamedDecl &nd);
  /// Internal-linkage functions and variables sharing a USR, in the order they
  /// were first named; see header_internal_suffix.
  std::unordered_map<std::string, std::vector<const clang::Decl *>>
    internal_copies;

  virtual bool get_function(const clang::FunctionDecl &fd, exprt &new_expr);

  bool get_function_signature(const clang::FunctionDecl &fd, code_typet &type);

  virtual bool get_function_body(
    const clang::FunctionDecl &fd,
    exprt &new_expr,
    const code_typet &ftype);

  /**
   *  Annotate a function's type with its C++ exception specification.
   *  No-op in C (which has no exception specifications); overridden in the
   *  C++ frontend to record noexcept / dynamic-throw specifications as
   *  function-boundary metadata on the function type.
   */
  virtual void
  annotate_exception_specification(const clang::FunctionDecl &, typet &)
  {
  }

  /**
   *  Parse function parameters
   *  This function simply contains a loop to populate the code argument list
   *  and calls get_function_param to parse each individual parameter.
   */
  virtual bool get_function_params(
    const clang::FunctionDecl &fd,
    code_typet::argumentst &params);
  /**
   *  Parse each individual parameter of the function
   */
  bool get_function_param(const clang::ParmVarDecl &pd, exprt &param);
  /*
   * This function determines whether we should name an unnamed function
   * parameter and continue to add its symbol.
   *
   * Params:
   *  pd: the clang AST node for the function parameter we are currently dealing
   * with id: id for this function parameter name: name for this function
   * parameter param: ESBMC's IR representing the function parameter
   */
  virtual void name_param_and_continue(
    const clang::ParmVarDecl &pd,
    std::string &id,
    std::string &name,
    exprt &param);

  virtual bool get_struct_union_class(const clang::RecordDecl &recordd);

  /*
   * Get class fields of the type `clang::Decl::Field`
   *
   * Params:
   *  recordd: clang AST of the class we are currently dealing with
   *  type: ESBMC IR representing the class' type
   */
  virtual bool get_struct_union_class_fields(
    const clang::RecordDecl &recordd,
    struct_union_typet &type);

  /*
   * This function not only gets class method but also gets
   * the other declarations inside a class. The declarations can be
   * of any valid type other than `clang::Decl::Field`,
   * such as a class constructor of the type `clang::Decl::CXXConstructor`,
   * or a class static member of the type `clang::Decl::Var`
   *
   * Params:
   *  recordd: clang AST of the class we are currently dealing with
   *  type: ESBMC IR representing the class' type
   */
  virtual bool get_struct_union_class_methods_decls(
    const clang::RecordDecl &recordd,
    typet &type);

  virtual bool get_type(const clang::QualType &type, typet &new_type);

  virtual bool get_type(const clang::Type &the_type, typet &new_type);

  void get_ref_to_struct_type(typet &type);

  bool get_builtin_type(const clang::BuiltinType &bt, typet &new_type);

  bool get_bitfield_type(
    const clang::FieldDecl &,
    const typet &orig_type,
    typet &new_type);

  /* If `fd` is a bitfield, replace `t` with the bitfield-wrapped type
   * carrying the #bitfield/width-N marker symex relies on. No-op otherwise.
   * Centralises the wrapping logic shared by struct-component construction,
   * member-expression lowering, and ctor member-initialiser-list lowering. */
  bool wrap_bitfield_type_if_needed(const clang::FieldDecl &fd, typet &t);

  /* If `vd` is a flexible array member, give its array type `t` size zero:
   * C17 6.7.2.1p18 sizes the struct as if the member were omitted. Every site
   * that lowers a field's type must agree, or members and components differ. */
  void size_flexible_array_member(const clang::ValueDecl &vd, typet &t);

  /* If the initializer of `vd` lists elements for its flexible array member, a
   * GNU extension, `object` is the variable with a type that has room for them.
   * Otherwise `object` is left nil. */
  bool get_flexible_object(const clang::VarDecl &vd, exprt &object);

  /* Cast `value`, which initializes `vd`, to its `type`, or give both `symbol`
   * and `value` the larger type that get_flexible_object finds. */
  bool convert_initializer_type(
    const clang::VarDecl &vd,
    const typet &type,
    symbolt &symbol,
    exprt &value);

  virtual bool get_expr(const clang::Stmt &stmt, exprt &new_expr);

  /** Convert the body of a selection or loop statement. A body that is not a
   *  CompoundStmt is still a block of its own (C11 6.8.4p3, 6.8.5p5), so the
   *  declarations it introduces, e.g. compound literals, end with it. */
  bool get_scoped_body(const clang::Stmt &body, exprt &new_expr);

  bool get_base_flattened_inits(
    const clang::InitListExpr &init,
    std::vector<exprt> &flat);

  bool
  get_list_inits(const clang::InitListExpr &init, std::vector<exprt> &flat);
  bool get_list_element(const clang::Expr &init, exprt &new_expr);

  /* The value `init`'s array filler gives each element past its explicit
   * initialisers, or nil where that value is zero. */
  bool get_array_filler(const clang::InitListExpr &init, exprt &filler);

  bool get_enum_value(const clang::EnumConstantDecl *e, exprt &new_expr);

  virtual bool get_decl_ref(const clang::Decl &decl, exprt &new_expr);

  bool
  get_binary_operator_expr(const clang::BinaryOperator &binop, exprt &new_expr);

  void get_vector_comparison(
    const clang::BinaryOperator &binop,
    irep_idt relation,
    exprt lhs,
    exprt rhs,
    const typet &type,
    exprt &new_expr);

  bool get_compound_assign_expr(
    const clang::CompoundAssignOperator &compop,
    exprt &new_expr);

  virtual bool
  get_unary_operator_expr(const clang::UnaryOperator &uniop, exprt &new_expr);

  bool get_atomic_expr(const clang::AtomicExpr &atm, exprt &new_expr);

  /// Assign each output operand of a GCC asm statement the value the
  /// uninterpreted assembly may leave in it.
  bool get_gcc_asm_stmt(const clang::GCCAsmStmt &asm_stmt, exprt &new_expr);

  virtual bool get_member_expr(const clang::MemberExpr &memb, exprt &new_expr);

  bool get_cast_expr(const clang::CastExpr &cast, exprt &new_expr);

  /// Convert `expr` to its base subobject along the cast path [path_begin,
  /// path_end). `checked` maps a null pointer to null (CK_DerivedToBase);
  /// `operand_is_pure` allows `expr` to be read twice for that check;
  /// a side-effecting `operand_is_prvalue` is a temporary of its static class.
  /// `derived` is the class `expr` is, or points to, before the conversion.
  void convert_derived_to_base(
    exprt &expr,
    const typet &type,
    const clang::CXXRecordDecl *derived,
    const clang::CXXBaseSpecifier *const *path_begin,
    const clang::CXXBaseSpecifier *const *path_end,
    bool checked,
    bool operand_is_pure,
    bool operand_is_prvalue);

  /// Whether a class with (`has_virtual_bases`) or without virtual bases holds
  /// its bases' members directly instead of in base-subobject components.
  virtual bool flattens_virtual_bases(bool)
  {
    return false;
  }

  virtual bool get_base_to_derived_member_pointer(
    const clang::CastExpr &cast,
    exprt &expr,
    const typet &type);

  void get_default_symbol(
    symbolt &symbol,
    irep_idt module_name,
    typet type,
    irep_idt base_name,
    irep_idt unique_name,
    locationt location);

  virtual void
  get_decl_name(const clang::NamedDecl &vd, std::string &name, std::string &id);

  void
  get_start_location_from_stmt(const clang::Stmt &stmt, locationt &location);

  /// Report an initializer list none of get_expr's arms models, with its type
  /// and source location. Always returns true (conversion failed).
  bool report_unsupported_init_list(const clang::InitListExpr &init_stmt);

  /// Name in a NEON compare against zero's type code the lane type of the
  /// vector its operand was cast from, as clang's own codegen does.
  void set_neon_compare_zero_lane_type(
    const clang::CallExpr &call,
    side_effect_expr_function_callt &expr);

  void
  get_final_location_from_stmt(const clang::Stmt &stmt, locationt &location);

  void get_location_from_decl(const clang::Decl &decl, locationt &location);

  /// "file_function_line_column" of where decl begins, to name a declaration
  /// that has no name in the source.
  std::string get_decl_location_name(const clang::Decl &decl);

  void set_location(
    clang::PresumedLoc &PLoc,
    std::string &function_name,
    locationt &location);

  void get_presumed_location(
    const clang::SourceLocation &loc,
    clang::PresumedLoc &PLoc);

  bool convert_character_literal(
    const clang::CharacterLiteral &char_literal,
    exprt &dest);

  bool convert_string_literal(
    const clang::StringLiteral &string_literal,
    exprt &dest);

  bool convert_integer_literal(
    const clang::IntegerLiteral &integer_literal,
    exprt &dest);

  bool convert_float_literal(
    const clang::FloatingLiteral &floating_literal,
    exprt &dest);

  /*
   * Helper function to process an AlignedAttr and set the alignment on a type
   * Arguments:
   *   aattr: the AlignedAttr to process
   *   t: the type to set alignment on
   */
  bool
  process_aligned_attribute(const clang::AlignedAttr &aattr, typet &t) const;

  /*
   * Apply a record's packing and alignment attributes to its type
   * Arguments:
   *   rd: the record definition whose attributes to inspect
   *   t: the struct/union type to annotate
   */
  bool
  process_record_layout_attributes(const clang::RecordDecl &rd, typet &t) const;

  /*
   * add additional annotations if a class/struct/union field has alignment
   * attribute Arguments: field: clang AST representing the class/struct/union
   * field we are dealing with comp: a `component` in class/struct/union's
   * symbol type type: a class/struct/union's symbol type
   */
  bool check_alignment_attributes(
    const clang::FieldDecl *field,
    struct_typet::componentt &comp);

  /*
   * check if a class/struct/union's field has global storage
   * (e.g. static)
   * Arguments:
   *   field: clang AST representing the class/struct/union field we are dealing
   * with
   */
  bool is_field_global_storage(const clang::FieldDecl *field);

  /*
   * Function to check whether a member function call refers to
   * a virtual/overriding method.
   *
   * Params:
   *  - member: a clang::MemberExpr representing member access x.F or x->F where
   *  where F could be a field or a method
   *
   * For C, it always return false.
   */
  virtual bool perform_virtual_dispatch(const clang::MemberExpr &member);

  /*
   * Function to get the ESBMC IR representing a virtual function table dynamic
   * binding for "->" operator Turning x->F into x->X@vtable_pointer->F
   *
   * Params:
   *  - member: the method to which this MemberExpr refers
   *  - new_expr: ESBMC IR to represent `x->X@vtable_ptr->F`
   *
   * For C, it can't happen.
   */
  virtual bool
  get_vft_binding_expr(const clang::MemberExpr &member, exprt &new_expr);

  /*
   * Function to check whether a clang::FunctionDec represents a
   * clang::CXXMethodDecl that is virtual OR overrides another function
   *
   * Params:
   *  - fd: a clang::FunctionDec we are currently dealing with
   *
   * For C, it always return false.
   */
  virtual bool is_fd_virtual_or_overriding(const clang::FunctionDecl &fd);

  virtual bool is_aggregate_type(const clang::QualType &q_type);

  bool get_mangled_id(const clang::NamedDecl &nd, std::string &id);
  bool add_template_param_object(
    const clang::TemplateParamObjectDecl &tpo,
    const std::string &name,
    const std::string &id);
  bool get_APValue_expr(
    const clang::APValue &value,
    exprt &new_expr,
    const clang::QualType *type = nullptr);

  /*
   * Function to check whether a MemberExpr references to a static variable
   */
  bool is_member_decl_static(const clang::MemberExpr &member);

  /**
   * Rewrites references to builtin functions to their ESBMC counterparts.
   * Clang provides builtins for e.g. malloc, memcpy, etc. Instead of
   * re-implementing these functions in ESBMC, we rewrite references to e.g.
   * `__builtin_memcpy` to just `memcpy`.
   *
   * @param d declaration to rewrite (if it refers to a builtin function)
   * @param name name of the declaration
   * @param id id of the declaration
   */
  void rewrite_builtin_ref(
    const clang::Decl &d,
    std::string &name,
    std::string &id) const;

  bool is_unlowered_libc_builtin(const std::string &name) const;

  /// The structs and unions of C whose tag an earlier file defines with other
  /// members. A tag has no linkage (C11 6.2.2p6), so both are valid.
  std::unordered_set<const clang::RecordDecl *> later_tags;

  void collect_later_tags(
    const clang::DeclContext &context,
    std::unordered_set<std::string> &seen);

  /// What tells RECORD from the struct of the earlier file, or nothing.
  std::string later_tag_suffix(const clang::RecordDecl &record);
};

#endif /* CLANG_C_FRONTEND_CLANG_C_CONVERT_H_ */
