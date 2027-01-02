#ifndef CLANG_CPP_FRONTEND_CLANG_CPP_CONVERT_H_
#define CLANG_CPP_FRONTEND_CLANG_CPP_CONVERT_H_

#define __STDC_LIMIT_MACROS
#define __STDC_FORMAT_MACROS

#include <clang-c-frontend/clang_c_convert.h>
#include <optional>
#include <unordered_map>

class clang_cpp_convertert : public clang_c_convertert
{
public:
  clang_cpp_convertert(
    contextt &_context,
    std::unique_ptr<clang::ASTUnit> &_AST,
    irep_idt _mode);
  ~clang_cpp_convertert() override = default;

protected:
  // this_map contains key-value pairs in the form of <method address,
  // <identifier, type>>
  typedef std::unordered_map<std::size_t, std::pair<std::string, typet>>
    this_mapt;
  this_mapt this_map;

  // The functions with a default member initializer that is being converted,
  // the innermost last.
  std::vector<const clang::FunctionDecl *> default_init_function;

  bool get_decl(const clang::Decl &decl, exprt &new_expr) override;

  void get_decl_name(
    const clang::NamedDecl &nd,
    std::string &name,
    std::string &id) override;

  /**
   *  Get reference to a declared variable or function, e.g:
   *   - getting the callee for CXXConstructExpr
   *   - getting the object for DeclRefExpr
   */
  bool get_decl_ref(const clang::Decl &decl, exprt &new_expr) override;

  bool get_type(const clang::QualType &type, typet &new_type) override;

  bool get_type(const clang::Type &the_type, typet &new_type) override;

  bool get_method(const clang::CXXMethodDecl &md, exprt &new_expr);

  bool get_method_declaration(
    const clang::CXXMethodDecl &md,
    const symbolt *&symbol);

  void annotate_exception_specification(
    const clang::FunctionDecl &fd,
    typet &type) override;

  /**
   *  Get reference for constructor callsite
   */
  bool get_constructor_call(
    const clang::CXXConstructExpr &constructor_call,
    exprt &new_expr);

#if CLANG_VERSION_MAJOR <= 15
#  define CAPTURE_VARIABLE_TYPE clang::VarDecl
#else
#  define CAPTURE_VARIABLE_TYPE clang::ValueDecl
#endif
  /*
   *  Map captured variables and this to the non-static members storing their
   *  values or references.
   *  Arguments:
   *   is_lambda_operator: the lambda operator is being converted
   *   captures: populated with the mapping from captured variables to the
   *             corresponding fields.
   *   thisCapture:	the field declaration for the This capture.
   */
  typedef llvm::DenseMap<const CAPTURE_VARIABLE_TYPE *, clang::FieldDecl *>
    field_mapt;
  typedef std::
    unordered_map<std::size_t, std::pair<field_mapt, clang::FieldDecl *>>
      cap_mapt;
  cap_mapt cap_map;

  bool is_lambda() const
  {
    if (!current_functionDecl)
      return false;

    if (
      const auto *methodDecl =
        llvm::dyn_cast<clang::CXXMethodDecl>(current_functionDecl))
    {
      const auto *parent = methodDecl->getParent();
      if (parent && parent->isLambda())
        return true;
    }
    return false;
  }

  bool get_function_body(
    const clang::FunctionDecl &fd,
    exprt &new_expr,
    const code_typet &ftype) override;
  bool get_new_initializer(const clang::CXXNewExpr &ne, exprt &new_expr);

  bool get_member_initializer(
    const clang::Expr &init,
    const typet &member_type,
    exprt &rhs);
  bool get_base_initializer(
    const clang::CXXCtorInitializer &init,
    const irep_idt &this_id,
    exprt &initializer);

  /** Body for a lambda's static invoker: forward to the closure's
   *  operator(). Clang synthesises this in CodeGen, so the AST has none. */
  bool build_lambda_static_invoker(
    const clang::CXXMethodDecl &invoker,
    exprt &new_expr);

  /**
   *  Get function params for C++
   *  contains conversion routines specific to C++ class member functions
   */
  bool get_function_params(
    const clang::FunctionDecl &fd,
    code_typet::argumentst &params) override;

  void name_param_and_continue(
    const clang::ParmVarDecl &pd,
    std::string &id,
    std::string &name,
    exprt &param) override;

  std::string constref_suffix = "ref";

  /**
   *  Add implicit `this' when parsing C++ class member functions, e.g:
   *  class t1 { int i; t1(){i = 1} };
   *  The implicit `this' within the constructor is represented by symbol:
   *   - t1() symbol.type:   void (t1*)
   *   - t1() symbol.value:  { t1->i = 1; }
   */
  bool get_function_this_pointer_param(
    const clang::CXXMethodDecl &fd,
    code_typet::argumentst &params);

  bool get_struct_union_class(const clang::RecordDecl &rd) override;

  bool get_var(const clang::VarDecl &vd, exprt &new_expr) override;
  const clang::Expr &elided_copy_source(const clang::Expr &init) override;

  bool get_struct_union_class_fields(
    const clang::RecordDecl &rd,
    struct_union_typet &type) override;

  bool get_struct_union_class_methods_decls(
    const clang::RecordDecl &rd,
    typet &type) override;

  /*
   * Deal with ClassTemplateDecl or FunctionTemplateDecl or
   * a class or function template declaration respectively.
   * For C++14 and above, this function might be extended to deal
   * with VarTemplateDecl for variable template.
   */
  template <typename TemplateDecl>
  bool get_template_decl(
    const TemplateDecl &D,
    bool DumpExplicitInst,
    exprt &new_expr);

  template <typename SpecializationDecl>
  bool get_template_decl_specialization(
    const SpecializationDecl *D,
    bool DumpExplicitInst,
    exprt &new_expr);

  bool get_expr(const clang::Stmt &stmt, exprt &new_expr) override;

  void
  build_member_from_component(const clang::FunctionDecl &fd, exprt &component);

  /*
   * Append the implicit chain of member-subobject and base-subobject
   * destructor calls to the body of a CXXDestructor. C++ [class.dtor]/9
   * requires that, after the user-written body runs, each non-static data
   * member is destroyed in reverse declaration order, then each direct
   * non-virtual base in reverse declaration order. Clang does not emit
   * these calls in the AST body (they are codegen-only in a real compiler),
   * so the C++ frontend has to synthesise them here.
   */
  bool
  build_destructor_chain(const clang::CXXDestructorDecl &dd, code_blockt &body);

public:
  /*
   * The destructor calls of one subobject of a class, and the subobject's
   * position in construction order: the direct non-virtual bases, then the
   * members, numbered from 0.
   */
  struct subobject_destructort
  {
    std::size_t position;
    code_blockt calls;
  };

protected:
  const this_mapt::mapped_type &
  method_this(const clang::CXXMethodDecl &md) const;
  const symbolt *nontrivial_destructor(const clang::CXXRecordDecl *rec);
  bool member_destructor(
    const clang::FieldDecl &field,
    const exprt &deref,
    code_blockt &calls);
  code_function_callt base_destructor(
    const symbolt &sym,
    const clang::CXXRecordDecl &base,
    const clang::CXXMethodDecl &md);

  /*
   * The members and direct non-virtual bases of md's class whose destructor
   * is non-trivial, in destruction order, with `this` taken from md.
   */
  bool subobject_destructors(
    const clang::CXXMethodDecl &md,
    std::vector<subobject_destructort> &out);

  /*
   * Whether this translation unit's own code throws or catches. If not, no
   * constructor gets the handler that unwinds its subobjects, so the program
   * stays out of exception lowering and pays nothing for it.
   */
  std::optional<bool> uses_exceptions;
  bool user_code_uses_exceptions();

  /*
   * try { tried } catch (...) { handler; throw; }
   */
  codet rethrowing_catch(const code_blockt &tried, code_blockt handler);

  /*
   * Run cd's class destructor when the body of the delegating constructor cd,
   * which starts at body_start in body, exits by an exception.
   */
  bool destroy_object_on_body_unwind(
    const clang::CXXConstructorDecl &cd,
    std::size_t body_start,
    code_blockt &body);

  /*
   * Destroy the subobjects a constructor has built when an exception leaves
   * it ([except.ctor]/3), or a delegating constructor's object when its body
   * throws ([except.ctor]/4). starts[i] is where the code of cd's i-th
   * initializer begins in body, and starts.back() where its own body does.
   */
  bool unwind_constructed_subobjects(
    const clang::CXXConstructorDecl &cd,
    const std::vector<std::size_t> &starts,
    code_blockt &body);

  /*
   * Put a constructor's converted initializers at the start of its body.
   */
  bool insert_constructor_initializers(
    const clang::CXXConstructorDecl &cd,
    exprt::operandst &initializers,
    std::vector<std::size_t> starts,
    const symbolt *array_init_sym,
    code_blockt &body);

  /*
   * The `this` a base destructor is called with: the address of the derived
   * object's base subobject, not the derived object itself.
   */
  exprt base_this(
    const clang::CXXRecordDecl &base,
    const exprt &deref,
    const irep_idt &this_id,
    const typet &this_ptr_type);

  /*
   * Add additional annotations for class/struct/union fields
   * Arguments:
   *  field: clang AST node representing the field we are dealing with
   *  type:  ESBMC's typet representing the type of the class we are currently
   * dealing with comp: the `component` representing the field
   */
  bool annotate_class_field(
    const clang::FieldDecl &field,
    const struct_union_typet &type,
    struct_typet::componentt &comp);

  /*
   * Add access in class symbol type's component:
   *  0: component:
   *    * access: public
   */
  bool annotate_class_field_access(
    const clang::FieldDecl &field,
    struct_typet::componentt &comp);

  /*
   * Get access from any clang Decl (field, method .etc)
   */
  bool get_access_from_decl(const clang::Decl &decl, std::string &access);

  /*
   * Get the symbol from the context for a C++ function
   *
   * Returns:
   *  fd_symb: pointer of the function symbol
   * Arguments:
   *  fd: Clang AST for this function declaration
   */
  symbolt *get_fd_symbol(const clang::FunctionDecl &fd);

  /*
   * Add additional annotations for class/struct/union methods:
   * 0: component
   *    * type: code
   *      * #member_name: tag-MyClasss
   *      * return_type: constructor
   *    * from_base: 1
   *    * access: public
   *    * name: MyMethodName
   *    * #location:
   * Arguments:
   *  cxxmdd:   clang AST node representing the method we are dealing with
   *  new_expr: the `component` in class/struct/union symbol type
   *  fd: clang AST node representing the function declaration we are dealing
   * with
   */
  bool
  annotate_class_method(const clang::CXXMethodDecl &cxxmdd, exprt &new_expr);
  /*
   * Flag copy constructor.
   *
   * Arguments:
   *  cxxmdd: clang AST node representing the constructor we are dealing with
   *  rtn_type: the corresponding return type node
   */
  void annotate_implicit_copy_move_ctor_union(
    const clang::CXXMethodDecl &cxxmdd,
    typet &ctor_return_type);
  /*
   * Flag return type in ctor or dtor by setting it to the marker type
   * `constructor` (or `destructor`), e.g. a constructor gets:
   * * return_type: constructor
   *
   * Arguments:
   *  cxxmdd: clang AST node representing the ctor/dtor we are dealing with
   *  rtn_type: the corresponding return type node
   */
  void annotate_ctor_dtor_rtn_type(
    const clang::CXXMethodDecl &cxxmdd,
    typet &rtn_type);

  /*
   * A reference to the ctor or dtor md, with its `this` parameter, whether or
   * not md has been converted yet.
   */
  bool get_ctor_dtor_ref(const clang::CXXMethodDecl &md, exprt &new_expr);
  bool is_copy_or_move_ctor(const clang::DeclContext &dcxt);

  /*
   * When getting a function call to ctor, we might call the base ctor from a
   * derived class ctor Need to wrap derived class `this` in a typecast expr and
   * convert to the base `this`, e.g.: Base( (Base*) this)
   *
   * Arguments:
   *  callee_decl: base ctor symbol
   *  call: function call statement to the base ctor
   *  initializer: this is an intermediate data structure containing the
   * information of derived `this`
   */
  void gen_typecast_base_ctor_call(
    const exprt &callee_decl,
    side_effect_expr_function_callt &call,
    exprt &initializer);

  /*
   * Constructors of a class with virtual bases carry a hidden trailing
   * `__is_complete` boolean parameter that models the Itanium C1/C2 split:
   * only the most-derived (complete-object) constructor initialises the
   * shared virtual base subobjects, while base-object constructor calls skip
   * them. This appends that parameter (and its symbol) for such constructors;
   * classes without virtual bases are left with their original signature.
   * See esbmc/esbmc#938.
   */
  bool get_cxx_constructor_is_complete_param(
    const clang::CXXConstructorDecl &cxxcd,
    code_typet::argumentt &param);

  /*
   * This is an ancillary function deciding whether we need
   * need to build an new_object when dealing with constructor_call
   */
  bool need_new_object(
    const clang::Stmt *parentStmt,
    const clang::CXXConstructExpr &call);

  /*
   * Methods to pull bases in
   */
  // Bases are collected in declaration order, ancestors first, not
  // alphabetical. That order defines the flattened component layout, which is
  // the only offset oracle the base-offset paths (dtor/cast/thunk) may use:
  // clang's getBaseClassOffset disagrees with it once a virtual base makes the
  // primary-base rule apply (#7025). See #1866, #3894 and
  // docs/design/cpp-multiple-inheritance-subobjects.md.
  using base_map =
    std::vector<std::pair<std::string, const clang::CXXRecordDecl *>>;
  /*
   * Recursively get the bases for this derived class.
   *
   * Params:
   *  - cxxrd: clang AST representing the class/struct we are currently dealing
   * with
   *  - map: ordered list of (class_id, base clang AST) in declaration order,
   * deduped
   */
  bool get_base_map(const clang::CXXRecordDecl &cxxrd, base_map &map);
  /*
   * Check whether we've already got this component in a class type
   * Avoid copying duplicate component from a base class type to the derived
   * class type.
   *
   * Params:
   *  - component: the component to be copied from a base class to the derived
   * class type
   *  - type: ESBMC IR representing the derived class type
   */
  bool is_duplicate_component(
    const struct_typet::componentt &component,
    const struct_union_typet &type);
  /*
   * Check whether we've already got this method in a class type
   * Avoid copying duplicate method from a base class type to the derived class
   * type.
   *
   * Params:
   *  - method: the method to be copied from a base class to the derived class
   * type
   *  - type: ESBMC IR representing the derived class type
   */
  bool is_duplicate_method(
    const struct_typet::componentt &method,
    const struct_union_typet &type);
  /*
   * Copy components and methods from base class(es) to the derived class type
   * For virtual base class, we only copy it once.
   *
   * Params:
   *  - map: this map contains all base class(es) of this class
   * std::map<class_id, pointer to clang AST of base class>
   *  - type: ESBMC IR representing the class' type
   */
  /* A translation unit with a polymorphic virtual base keeps the legacy
   * flattened layout: dispatching through the shared base needs thunks and
   * dynamic_cast offsets that follow the complete object. Otherwise each class
   * nests its bases and stores every virtual base once, reached through a
   * "@vbaseoff@" offset. See #1866, #3894. */
  void get_base_components_methods(
    base_map &map,
    struct_union_typet &type,
    bool has_virtual_bases,
    const clang::CXXRecordDecl &cxxrd);

  code_blockt wire_vbase_offsets(const exprt &this_expr);
  void add_vbase_offset_wiring(
    const clang::CXXConstructorDecl &cxxcd,
    const code_typet &ctor_type,
    exprt::operandst &initializers);
  void add_vbase_components(
    const clang::CXXRecordDecl &cxxrd,
    struct_union_typet &type);

  /* Whether virtual bases are stored once and reached through "@vbaseoff@"
   * offsets. One layout applies to the whole translation unit, so a base never
   * disagrees with the class derived from it: it is the flattened layout as
   * soon as any class has a polymorphic virtual base, as the stream models do.
   */
  bool uses_vbase_offsets();
  bool flattens_virtual_bases(bool has_virtual_bases) override;
  std::optional<bool> vbase_offsets;

  /*
   * Methods for virtual tables and virtual pointers
   *  TODO: add link to wiki page
   */
  std::string vtable_type_prefix = "virtual_table::";
  std::string vtable_ptr_suffix = "@vtable_pointer";
  /* Leading component of every vtable type: a pointer to the printed name of
   * the most-derived class the vtable belongs to. Reading it through an
   * object's vptr is how `typeid` recovers the dynamic type (#6310). */
  static irep_idt rtti_name_component_id(const irep_idt &vtable_type_id);
  static struct_typet::componentt
  rtti_name_component(const irep_idt &vtable_type_id);
  /* The single spelling of a type used as typeid identity; see #6310. */
  std::string rtti_type_name(const clang::QualType &qtype);
  std::string rtti_type_name(const clang::CXXRecordDecl &rd);
  exprt typeid_object(
    const exprt &value,
    const std::string &type_name,
    const clang::Stmt &stmt,
    bool dynamic);
  // if a class/struct has vptr component, it needs to be initialized in ctor
  bool has_vptr_component = false;
  std::string thunk_prefix = "thunk::";
  std::string base_member_prefix = "base_member::";
  std::string vcall_prefix = "virtual_call::";
  using function_switch = std::map<irep_idt, exprt>;
  using switch_table = std::map<irep_idt, function_switch>;
  using overriden_map = std::map<std::string, const clang::CXXMethodDecl &>;
  /*
   * traverse methods to:
   *  1. convert virtual methods and add them to class' type
   *  2. If there is no existing vtable type symbol,
   *    add virtual table type symbol in the context
   *    and the virtual pointer.
   *    Then add a new entry in the vtable.
   *  3. If vtable type symbol exists, do not add it or the vptr,
   *    just add a new entry in the existing vtable.
   *  4. If method X overrides a base method,
   *    add a thunk function that does late casting of the `this` parameter
   *    and redirects the call to the overriding function (i.e. method X itself)
   *
   *  Last but not least, set up the vtable varaible symbols (i.e. these are the
   * struct variables instantiated from the vtable type symbols)
   */
  bool get_struct_class_virtual_methods(
    const clang::CXXRecordDecl &cxxrd,
    struct_typet &type);
  /*
   * additional annotations for virtual or overriding methods
   *
   * Params:
   *  - md: the virtual method AST we are currently dealing with
   *  - comp: the `component` as in `components` list in class type IR
   *    this `component` represents the type of the virtual method
   */
  bool annotate_virtual_overriding_methods(
    const clang::CXXMethodDecl &md,
    struct_typet::componentt &comp);
  /* Whether the conversion of the class with this type has finished. */
  bool is_complete_class(const struct_typet &type) const;
  /*
   * Check the existence of virtual table type symbol.
   * If it exists, return its pointer. Otherwise, return nullptr.
   */
  symbolt *check_vtable_type_symbol_existence(const struct_typet &type);
  /*
   * Add virtual table(vtable) type symbol.
   * This is added as a type symbol in the symbol table.
   *
   * This is done the first time when we encounter a virtual method in a class
   */
  symbolt *add_vtable_type_symbol(
    const struct_typet::componentt &comp,
    struct_typet &type);
  /*
   * Add virtual pointer(vptr).
   * Vptr is NOT a symbol but rather simply added as a component to the class'
   * type.
   *
   * This is done the first time we encounter a virtual method in a class
   */
  void add_vptr(struct_typet &type);
  /*
   * Add an entry to the virtual table type
   *
   * This is done when NOT the first time we encounter a virtual method in a
   * class in which case we just want to add a new entry to the virtual table
   * type
   */
  void add_vtable_type_entry(
    struct_typet &type,
    struct_typet::componentt &comp,
    symbolt *vtable_type_symbol);

  /*
   * Get the overriden methods to which we need to create thunks.
   *
   * Params:
   *  - md: clang AST of the overriding method
   *  - map: key: a map that takes method id as key and pointer to the overriden
   * method AST
   */
  void
  get_overriden_methods(const clang::CXXMethodDecl &md, overriden_map &map);
  /*
   * add a thunk function for each overriding method
   *
   * Params:
   *  - md: clang AST of the overriden method in base class
   *  - component: ESBMC IR representing the the overriding method in derived
   * class' type
   *  - type: ESBMC IR representing the derived class' type
   */
  void add_thunk_method(
    const clang::CXXMethodDecl &md,
    const struct_typet::componentt &component,
    struct_typet &type);
  /*
   * change the type of 'this' pointer from derived class type to base class
   * type
   */
  void update_thunk_this_type(
    typet &thunk_symbol_type,
    const std::string &base_class_id);
  /*
   * Add symbol for arguments of the thunk method
   * Params:
   *  - thunk_func_symb: function symbol for the thunk method
   */
  void add_thunk_method_arguments(symbolt &thunk_func_symb);
  /*
   * Add thunk function body
   * Params:
   *  - thunk_func_symb: function symbol for the thunk method
   *  - component: ESBMC IR representing the the overriding method in derived
   * class' type
   */
  void add_thunk_method_body(
    symbolt &thunk_func_symb,
    const struct_typet::componentt &component);
  /*
   * Add thunk body that contains return value
   * Params:
   *  - thunk_func_symb: function symbol for the thunk method
   *  - component: ESBMC IR representing the the overriding method in derived
   * class' type
   *  - late_cast_this: late casting of `this`
   */
  void add_thunk_method_body_return(
    symbolt &thunk_func_symb,
    const struct_typet::componentt &component,
    const exprt &late_cast_this);
  /*
   * Add thunk body that does NOT contain return value
   * Params:
   *  - thunk_func_symb: function symbol for the thunk method
   *  - component: ESBMC IR representing the the overriding method in derived
   * class' type
   *  - late_cast_this: late casting of `this`
   */
  void add_thunk_method_body_no_return(
    symbolt &thunk_func_symb,
    const struct_typet::componentt &component,
    const exprt &late_cast_this);
  /*
   * Add thunk function as a `method` in the derived class' type
   * Params:
   *  - thunk_func_symbol: thunk function symbol
   *  - type: derived class' type
   *  - comp: `component` representing the overriding function
   */
  void add_thunk_component_to_type(
    const symbolt &thunk_func_symb,
    struct_typet &type,
    const struct_typet::componentt &comp,
    const irep_idt &virtual_name);
  /*
   * Set an intuitive name to thunk function
   */
  void
  set_thunk_name(symbolt &thunk_func_symb, const std::string &base_class_id);
  /*
   * Recall that we mode the virtual function table as struct of function
   * pointers. This function adds the symbols for these struct variables.
   *
   * Params:
   *  - cxxrd: clang AST node representing the class/struct we are currently
   * dealing with
   *  - type: ESBMC IR representing the type the class/struct we are currently
   * dealing with
   *  - vft_value_map: representing the vtable value maps for this class/struct
   * we are currently dealing with
   */
  void setup_vtable_struct_variables(
    const clang::CXXRecordDecl &cxxrd,
    const struct_typet &type);
  /*
   * This function builds the vtable value map -
   * a map representing the function switch table
   * with each key-value pair in the form of:
   *  Class X : {VirtualName Y : FunctionID}
   *
   * where X represents the name of a virtual/thunk/overriding function and
   * function ID represents the actual function we are calling when calling the
   * virtual/thunk/overriding function via a Class X* pointer, something like:
   *   xptr->Y()
   *
   * Params:
   *  - struct_type: ESBMC IR representing the type of the class/struct we are
   * currently dealing with
   *  - vtable_value_map: representing the vtable value maps for this
   * class/struct we are currently dealing with
   */
  void build_vtable_map(
    const struct_typet &struct_type,
    switch_table &vtable_value_map);
  /*
   * Create the vtable variable symbols and add them to the symbol table.
   * Each vtable variable represents the actual function switch table, which
   * is modelled as a struct of function pointers, e.g.:
   *  Vtable tag.Base@Base =
   *    {
   *      .do_something = &TagBase::do_someting();
   *    };
   *
   * Params:
   *  - cxxrd: clang AST node representing the class/struct we are currently
   * dealing with
   *  - struct_type: ESBMC IR representing the type the class/struct we are
   * currently dealing with
   *  - vtable_value_map: representing the vtable value maps for this
   * class/struct we are currently dealing with
   */
  void add_vtable_variable_symbols(
    const clang::CXXRecordDecl &cxxrd,
    const struct_typet &struct_type,
    const switch_table &vtable_value_map);

  /*
   * Lower a C++ dynamic_cast expression. Lives next to the vtable code in
   * clang_cpp_convert_vft.cpp because the runtime check compares against
   * vtable variable addresses, which this file already names. Falls back
   * to a structural typecast for the cases the helper does not yet cover
   * (void*, dynamic_cast<T&>, virtual inheritance, missing vtable
   * symbols) so it stays compatible with the legacy CK_Dynamic behaviour
   * for those.
   */
  bool
  build_dynamic_cast(const clang::CXXDynamicCastExpr &cast, exprt &new_expr);

  /*
   * Side table populated as we register vtable variables in
   * add_vtable_variable_symbols: maps a vptr-owning class id (e.g.
   * "tag-Base") to every concrete class that has a vtable variable for
   * that vptr. build_dynamic_cast consults it directly instead of walking
   * every CXXRecordDecl in the TU and probing the symbol table per cast.
   *
   * Pre-registered for the class currently being processed (via
   * pre_register_inherited_vtables) so that dynamic_cast inside an inline
   * method body sees its own class as a candidate D — the "real"
   * registration in add_vtable_variable_symbols runs after method bodies
   * are converted, which is too late for that body.
   */
  std::map<irep_idt, std::unordered_set<const clang::CXXRecordDecl *>>
    vtable_classes_per_vptr_;

  /*
   * Pre-register cxxrd in vtable_classes_per_vptr_ for every base whose
   * vtable type symbol already exists, so that dynamic_cast<T&>(src) inside
   * cxxrd's own inline method bodies can identify cxxrd as a candidate D.
   * Bases are processed before derived classes, so any inherited vptr-class
   * already has its vtable type symbol in the table.
   */
  void pre_register_inherited_vtables(const clang::CXXRecordDecl &cxxrd);

  /*
   * Methods for resolving a clang::MemberExpr to virtual/overriding method
   */
  bool perform_virtual_dispatch(const clang::MemberExpr &member) override;
  bool is_md_virtual_or_overriding(const clang::CXXMethodDecl &cxxmd);
  bool is_fd_virtual_or_overriding(const clang::FunctionDecl &fd) override;
  bool get_vft_binding_expr(const clang::MemberExpr &member, exprt &new_expr)
    override;
  /*
   * Get the base dereference for VFT bound MemberExpr
   *
   * Params:
   *  - member: the method to which this MemberExpr refers
   *  - new_expr: ESBMC IR to represent x dereferencing as in
   * `x->X@vtable_ptr->F`
   */
  bool
  get_vft_binding_expr_base(const clang::MemberExpr &member, exprt &new_expr);
  /*
   * Get the vtable poitner dereferencing for VFT bound MemberExpr
   *
   * Params:
   *  - md: the method to which this MemberExpr refers
   *  - new_expr: ESBMC IR to represent X@Vtable_ptr dereferencing as in
   * `x->X@vtable_ptr->F`
   *  - base_deref: the base dereferencing expression incorporated in vtable
   * pointer dereferencing expression
   */
  void get_vft_binding_expr_vtable_ptr(
    const clang::CXXMethodDecl &md,
    exprt &new_expr,
    const exprt &base_deref);
  /*
   * Get the Function for VFT bound MemberExpr
   *
   * Params:
   *  - md: the method to which this MemberExpr refers
   *  - new_expr: ESBMC IR to represent F in `x->X@vtable_ptr->F`
   *  - vtable_ptr_deref: the vtable pointer dereferencing expression
   */
  bool get_vft_binding_expr_function(
    const clang::CXXMethodDecl &md,
    exprt &new_expr,
    const exprt &vtable_ptr_deref);
  /*
   * Get the function a pointer to the virtual member function md points to
   */
  bool get_virtual_member_function_pointer(
    const clang::CXXMethodDecl &md,
    exprt &new_expr);
  bool get_base_to_derived_member_pointer(
    const clang::CastExpr &cast,
    exprt &expr,
    const typet &type) override;
  /// Symbol, with argument symbols, of a function named after `method`.
  symbolt make_forwarding_symbol(
    const std::string &id,
    const std::string &name_prefix,
    const symbolt &method,
    const type2tc &type);
  /// Body of a function forwarding its arguments to `function`, with `this_arg`
  /// in place of its own `this`; returns what `function` returns.
  void set_forwarding_body(
    symbolt &thunk_symb,
    const exprt &function,
    const exprt &this_arg,
    const locationt &location);

  bool get_unary_operator_expr(
    const clang::UnaryOperator &uniop,
    exprt &new_expr) override;

  bool is_aggregate_type(const clang::QualType &q_type) override;
  /*
   * check if a method is Copy assignment Operator or
   * Move assignment Operator
   * Arguments:
   *  md: clang AST representing a C++ method
   */
  bool is_CopyOrMoveOperator(const clang::CXXMethodDecl &md);
  /*
   * check if a method is constructor or destructor
   * Arguments:
   *  md: clang AST representing a C++ method
   */
  bool is_ConstructorOrDestructor(const clang::CXXMethodDecl &md);
  /*
   * Check if expr is a temporary object
   * if not, convert expr to a temporary object
   * Arguments:
   *  expr: ESBMC IR to represent Function call
   */
  void make_temporary(exprt &expr);

  bool get_this(const clang::CXXThisExpr &this_expr, exprt &new_expr);
  bool names_aggregate(const clang::CXXThisExpr &e) const;
  bool initialize_members_in_order(const clang::Expr &init, exprt &literal);

  /* Lower a class-typed conditional operator to a single temporary_object whose
   * initializer branches, so both constructors target one object (guaranteed
   * elision). Sets `elided` when it applied; leaves it false for shapes that
   * keep the generic if_exprt lowering. Returns true on conversion error. */
  bool get_conditional_class_prvalue(
    const clang::ConditionalOperator &ternary,
    exprt &new_expr,
    bool &elided);

  // Lower the copy of an array, one element after the other.
  bool
  get_array_init_loop(const clang::ArrayInitLoopExpr &loop, exprt &new_expr);
  bool get_array_init_element(
    const clang::ArrayInitLoopExpr &loop,
    const exprt &common,
    exprt &new_expr);

  // The element being copied, and the source array of every enclosing loop.
  std::size_t array_init_index = 0;
  std::unordered_map<const clang::Stmt *, exprt> array_init_sources;

  bool get_new_storage(const clang::CXXNewExpr &ne, exprt &new_expr);
  bool get_dealloc_function(const clang::CXXDeleteExpr &de, exprt &new_expr);
  bool get_align_val(
    const clang::QualType &type,
    const clang::ParmVarDecl &param,
    exprt &align);

  /* Lower a non-allocating placement new to
   * comma(<initialize *(T*)place>, (T*)place); a side-effecting place is
   * first bound to a local, ({ void *p = place; <that comma on p>; }).
   * Returns true on error. */
  bool get_placement_new(
    const clang::CXXNewExpr &ne,
    const typet &t,
    const locationt &location,
    exprt &new_expr);

  bool get_member_expr(const clang::MemberExpr &memb, exprt &new_expr) override;
};

#endif /* CLANG_CPP_FRONTEND_CLANG_CPP_CONVERT_H_ */
