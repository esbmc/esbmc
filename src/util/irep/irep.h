#ifndef CPROVER_IREP_H
#define CPROVER_IREP_H

#include <cassert>
#include <list>
#include <map>
#include <string>
#include <vector>
#include <atomic>

#define SHARING

#include <util/irep/irep_idt.h>
#include <util/base/threads.h>

typedef std::hash<irep_idt> irep_id_hash;

#define forall_irep(it, irep)                                                  \
  for (irept::subt::const_iterator it = (irep).begin(); it != (irep).end();    \
       it++)

#define Forall_irep(it, irep)                                                  \
  for (irept::subt::iterator it = (irep).begin(); it != (irep).end(); it++)

#define forall_named_irep(it, irep)                                            \
  for (irept::named_subt::const_iterator it = (irep).begin();                  \
       it != (irep).end();                                                     \
       it++)

#define Forall_named_irep(it, irep)                                            \
  for (irept::named_subt::iterator it = (irep).begin(); it != (irep).end();    \
       it++)

class typet;

class irept
{
public:
  typedef std::vector<irept> subt;
  // typedef std::list<irept> subt;

  typedef std::map<irep_idt, irept> named_subt;

  // Dump contents of irep to stdout. Debugging only.
  void dump() const;

  bool is_nil() const
  {
    return id() == "nil";
  }
  bool is_not_nil() const
  {
    return id() != "nil";
  }

  explicit irept(const irep_idt &_id);

#ifdef SHARING
  irept() : data(nullptr)
  {
  }

  irept(const irept &irep) : data(irep.data)
  {
    if (data)
      counter_add(data->ref_count, 1u, std::memory_order_relaxed);
  }

  irept &operator=(const irept &irep)
  {
    if (this == &irep)
      return *this;

    dt *new_data = irep.data;
    if (new_data)
      counter_add(new_data->ref_count, 1u, std::memory_order_relaxed);

    dt *old_data = data;
    data = new_data;
    remove_ref(old_data);

    return *this;
  }

  ~irept()
  {
    remove_ref(data);
    data = nullptr;
  }
#else
  irept()
  {
  }
#endif

  const irep_idt &id() const
  {
    return read().data;
  }

  const std::string &id_string() const
  {
    return read().data.as_string();
  }

  void id(const irep_idt &_data)
  {
    write().data = _data;
  }

  // These methods should be protected; however to make things play nice with
  // the C++ frontend right now, they're made public.
  // protected:
  // This class has to be able to fiddle with ireps directly.
  friend class irep_serializationt;

  const irept &find(const irep_idt &name) const;
  irept &add(const irep_idt &name);

  const std::string &get_string(const irep_idt &name) const
  {
    return get(name).as_string();
  }

  const irep_idt &get(const irep_idt &name) const;
  bool get_bool(const irep_idt &name) const;

  void set(const irep_idt &name, const irep_idt &value)
  {
    add(name).id(value);
  }

  void set(const irep_idt &name, const long value);
  void set(const irep_idt &name, const irept &irep);
  // public:
  void remove(const irep_idt &name);
  void move_to_sub(irept &irep);
  void move_to_named_sub(const irep_idt &name, irept &irep);

  typet &type()
  {
    return (typet &)(add(s_type));
  }
  const typet &type() const
  {
    return (typet &)(find(s_type));
  }

  const irep_idt &identifier() const
  {
    return get(a_identifier);
  }

  const irep_idt &width() const
  {
    return get(a_width);
  }

  const irep_idt &statement() const
  {
    return get(a_statement);
  }

  const irep_idt &name() const
  {
    return get(a_name);
  }

  const irep_idt &component_name() const
  {
    return get(a_comp_name);
  }

  const irep_idt &tag() const
  {
    return get(a_tag);
  }

  const irep_idt &from() const
  {
    return get(a_from);
  }

  const irep_idt &file() const
  {
    return get(a_file);
  }

  const irep_idt &line() const
  {
    return get(a_line);
  }

  const irep_idt &function() const
  {
    return get(a_function);
  }

  const irept &function_irep() const
  {
    return find(a_function);
  }

  const irep_idt &column() const
  {
    return get(a_column);
  }

  const irep_idt &destination() const
  {
    return get(a_destination);
  }

  const irep_idt &access() const
  {
    return get(a_access);
  }

  const irep_idt &base_name() const
  {
    return get(a_base_name);
  }

  const irep_idt &comment() const
  {
    return get(a_comment);
  }

  const irep_idt &event() const
  {
    return get(a_event);
  }

  const irep_idt &literal() const
  {
    return get(a_literal);
  }

  const irep_idt &mode() const
  {
    return get(a_mode);
  }

  const irep_idt &module() const
  {
    return get(a_module);
  }

  const irep_idt &pretty_name() const
  {
    return get(a_pretty_name);
  }

  const irep_idt &derived_this_arg() const
  {
    return get(a_derived_this_arg);
  }

  bool base_ctor_derived() const
  {
    return get_bool(a_base_ctor_derived);
  }

  bool need_vptr_init() const
  {
    return get_bool(a_need_vptr_init);
  }

  const irep_idt &property() const
  {
    return get(a_property);
  }

  const irep_idt &size() const
  {
    return get(a_size);
  }

  const irept &size_irep() const
  {
    return find(a_size);
  }

  const irep_idt &integer_bits() const
  {
    return get(a_integer_bits);
  }

  const irep_idt &to() const
  {
    return get(a_to);
  }

  const irep_idt &type_id() const
  {
    return get(a_type_id);
  }

  const irept &arguments() const
  {
    return find(s_arguments);
  }

  const irept &components() const
  {
    return find(s_components);
  }

  const irept &cmt_type() const
  {
    return find(a_cmt_type);
  }

  const irept &return_type() const
  {
    return find(s_return_type);
  }

  const irept &body() const
  {
    return find(s_body);
  }

  const irept &member_irep() const
  {
    return find(s_member);
  }

  const irept &labels_irep() const
  {
    return find(s_labels);
  }

  const irept &bv() const
  {
    return find(s_bv);
  }

  const irept &targets() const
  {
    return find(s_targets);
  }

  const irept &variables() const
  {
    return find(s_variables);
  }

  const irept &object_type() const
  {
    return find(a_object_type);
  }

  const irept &initializer() const
  {
    return find(s_initializer);
  }

  const irept &cmt_size() const
  {
    return find(a_cmt_size);
  }

  const irept &code() const
  {
    return find(a_code);
  }

  const irept &guard() const
  {
    return find(a_guard);
  }

  const irept &location() const
  {
    return find(a_location);
  }

  const irept &declaration_type() const
  {
    return find(s_declaration_type);
  }

  const irept &decl_value() const
  {
    return find(s_decl_value);
  }

  const irept &end_location() const
  {
    return find(a_end_location);
  }

  const irept &symvalue() const
  {
    return find(s_symvalue);
  }

  const irept &cmt_location() const
  {
    return find(s_cmt_location);
  }

  const irept &decl_ident() const
  {
    return find(s_decl_ident);
  }

  const irept &elements() const
  {
    return find(s_elements);
  }

  bool is_dynamic_set() const
  {
    const irep_idt &c = get(a_dynamic);
    return (!c.empty());
  }

  bool dynamic() const
  {
    return get_bool(a_dynamic);
  }

  const irep_idt &cmt_base_name() const
  {
    return get(a_cmt_base_name);
  }

  const irep_idt &id_class() const
  {
    return get(a_id_class);
  }

  const irep_idt &cmt_identifier() const
  {
    return get(a_cmt_identifier);
  }

  const irep_idt &cformat() const
  {
    return get(a_cformat);
  }

  /// Owning class tag of a member function type, e.g. `tag-MyClass`.
  /// Written by the Solidity and Python frontends; **no reader left in the
  /// tree**. clang_cpp_adjust_code_gen used to locate a constructor's class
  /// symbol through it and now derives that from the `this` argument's pointee
  /// instead (docs/roadmap/frontends-to-irep2.md §50), so the remaining writes
  /// are dead and can go with their frontends' own slices.
  const irep_idt &member_name() const
  {
    return get(a_member_name);
  }

  /// Source-level *spelling* of a type, e.g. `signed char`, `long long`.
  /// Carries what IREP2's closed type system deliberately normalizes away.
  /// Three readers are presentation consumers (counterexample text, generated
  /// C, exception-id strings), but a fourth is not: the python frontend's
  /// `type_utils::is_char_type` asks whether an 8-bit bitvector is a character
  /// rather than an `int8`, and seven conversion sites branch on the answer, so
  /// dropping the spelling changes what is verified
  /// (docs/roadmap/scope-python-irep2.md §8). Carriage stays on the legacy
  /// irep.
  const irep_idt &cpp_type() const
  {
    return get(a_cpp_type);
  }

  const irep_idt &cmt_width() const
  {
    return get(a_cmt_width);
  }

  const irept &offsetof_type() const
  {
    return find(s_offsetof_type);
  }

  bool axiom() const
  {
    return get_bool(a_axiom);
  }

  bool cmt_constant() const
  {
    return get_bool(a_cmt_constant);
  }

  bool dfault() const
  {
    return get_bool(a_default);
  }

  bool ellipsis() const
  {
    return get_bool(a_ellipsis);
  }

  bool file_local() const
  {
    return get_bool(a_file_local);
  }

  bool hex_or_oct() const
  {
    return get_bool(a_hex_or_oct);
  }

  bool hide() const
  {
    return get_bool(a_hide);
  }

  bool implicit() const
  {
    return get_bool(a_implicit);
  }

  bool incomplete() const
  {
    return get_bool(a_incomplete);
  }

  bool initialization() const
  {
    return get_bool(a_initialization);
  }

  bool inlined() const
  {
    return get_bool(a_inlined);
  }

  bool invalid_object() const
  {
    return get_bool(a_invalid_object);
  }

  bool is_parameter() const
  {
    return get_bool(a_is_parameter);
  }

  bool is_expression() const
  {
    return get_bool(a_is_expression);
  }

  bool is_extern() const
  {
    return get_bool(a_is_extern);
  }

  bool is_macro() const
  {
    return get_bool(a_is_macro);
  }

  bool is_thread_local() const
  {
    return get_bool(a_is_thread_local);
  }

  bool is_type() const
  {
    return get_bool(a_is_type);
  }

  bool lvalue() const
  {
    return get_bool(a_lvalue);
  }

  bool reference() const
  {
    return get_bool(a_reference);
  }

  bool restricted() const
  {
    return get_bool(a_restricted);
  }

  bool static_lifetime() const
  {
    return get_bool(a_static_lifetime);
  }

  bool theorem() const
  {
    return get_bool(a_theorem);
  }

  bool cmt_unsigned() const
  {
    return get_bool(a_cmt_unsigned);
  }

  bool user_provided() const
  {
    return get_bool(a_user_provided);
  }

  bool cmt_volatile() const
  {
    return get_bool(a_cmt_volatile);
  }

  bool zero_initializer() const
  {
    return get_bool(a_zero_initializer);
  }

  void arguments(const irept &val)
  {
    set(s_arguments, val);
  }

  void decl_ident(const irept &val)
  {
    set(s_decl_ident, val);
  }

  void identifier(const irep_idt ident)
  {
    set(a_identifier, ident);
  }

  void statement(const irep_idt statm)
  {
    set(a_statement, statm);
  }

  void comment(const irep_idt cmt)
  {
    set(a_comment, cmt);
  }

  void component_name(const irep_idt name)
  {
    set(a_comp_name, name);
  }

  void hex_or_oct(const irep_idt which)
  {
    set(a_hex_or_oct, which);
  }

  void hex_or_oct(bool which)
  {
    set(a_hex_or_oct, which);
  }

  void cmt_width(const irep_idt width)
  {
    set(a_cmt_width, width);
  }

  void cmt_width(unsigned int width)
  {
    set(a_cmt_width, width);
  }

  void width(const irep_idt width)
  {
    set(a_width, width);
  }

  void width(unsigned int width)
  {
    set(a_width, width);
  }

  void cmt_unsigned(const irep_idt val)
  {
    set(a_cmt_unsigned, val);
  }

  void cmt_unsigned(bool val)
  {
    set(a_cmt_unsigned, val);
  }

  void property(const irep_idt prop)
  {
    set(a_property, prop);
  }

  void cmt_base_name(const irep_idt name)
  {
    set(a_cmt_base_name, name);
  }

  void name(const irep_idt val)
  {
    set(a_name, val);
  }

  void cformat(const irep_idt val)
  {
    set(a_cformat, val);
  }

  void member_name(const irep_idt val)
  {
    set(a_member_name, val);
  }

  void cpp_type(const irep_idt val)
  {
    set(a_cpp_type, val);
  }

  void remove_member_name()
  {
    remove(a_member_name);
  }

  void flavor(const irep_idt val)
  {
    set(a_flavor, val);
  }

  void function(const irep_idt val)
  {
    set(a_function, val);
  }

  void size(const irep_idt val)
  {
    set(a_size, val);
  }

  void size(const irept &val)
  {
    set(a_size, val);
  }

  void user_provided(const irep_idt val)
  {
    set(a_user_provided, val);
  }

  void user_provided(bool val)
  {
    set(a_user_provided, val);
  }

  void destination(const irep_idt val)
  {
    set(a_destination, val);
  }

  void cmt_constant(const irep_idt val)
  {
    set(a_cmt_constant, val);
  }

  void cmt_constant(bool val)
  {
    set(a_cmt_constant, val);
  }

  void base_name(const irep_idt val)
  {
    set(a_base_name, val);
  }

  void code(const irept &val)
  {
    set(a_code, val);
  }

  void component(const irep_idt val)
  {
    set(a_component, val);
  }

  void component(unsigned int val)
  {
    set(a_component, val);
  }

  void dfault(bool val)
  {
    set(a_default, val);
  }

  void dynamic(bool val)
  {
    set(a_dynamic, val);
  }

  void end_location(const irept &val)
  {
    set(a_end_location, val);
  }

  void ellipsis(bool val)
  {
    set(a_ellipsis, val);
  }

  void axiom(bool val)
  {
    set(a_axiom, val);
  }

  void event(const irep_idt &val)
  {
    set(a_event, val);
  }

  void file(const irep_idt val)
  {
    set(a_file, val);
  }

  void file_local(bool val)
  {
    set(a_file_local, val);
  }

  void guard(const irept &val)
  {
    set(a_guard, val);
  }

  void hide(bool val)
  {
    set(a_hide, val);
  }

  void id_class(unsigned int val)
  {
    set(a_id_class, val);
  }

  void cmt_identifier(const irep_idt val)
  {
    set(a_cmt_identifier, val);
  }

  void implicit(bool val)
  {
    set(a_implicit, val);
  }

  void incomplete(bool val)
  {
    set(a_incomplete, val);
  }

  void inlined(bool val)
  {
    set(a_inlined, val);
  }

  void invalid_object(bool val)
  {
    set(a_invalid_object, val);
  }

  void is_parameter(bool val)
  {
    set(a_is_parameter, val);
  }

  void is_expression(bool val)
  {
    set(a_is_expression, val);
  }

  void is_extern(bool val)
  {
    set(a_is_extern, val);
  }

  void is_macro(bool val)
  {
    set(a_is_macro, val);
  }

  void is_thread_local(bool val)
  {
    set(a_is_thread_local, val);
  }

  void is_type(bool val)
  {
    set(a_is_type, val);
  }

  void label(const irep_idt &val)
  {
    set(a_label, val);
  }

  void lhs(bool val)
  {
    set(a_lhs, val);
  }

  void line(const irep_idt &val)
  {
    set(a_line, val);
  }

  void line(unsigned int val)
  {
    set(a_line, val);
  }

  void location(const irept &val)
  {
    set(a_location, val);
  }

  void lvalue(bool val)
  {
    set(a_lvalue, val);
  }

  void mode(const irep_idt &val)
  {
    set(a_mode, val);
  }

  void module(const irep_idt &val)
  {
    set(a_module, val);
  }

  void object_type(const irept &val)
  {
    set(a_object_type, val);
  }

  void pretty_name(const irep_idt &val)
  {
    set(a_pretty_name, val);
  }

  void derived_this_arg(const irep_idt &val)
  {
    set(a_derived_this_arg, val);
  }

  void base_ctor_derived(bool val)
  {
    set(a_base_ctor_derived, val);
  }

  void need_vptr_init(bool val)
  {
    set(a_need_vptr_init, val);
  }

  void restricted(bool val)
  {
    set(a_restricted, val);
  }

  void cmt_size(const irept &val)
  {
    set(a_cmt_size, val);
  }

  void static_lifetime(bool val)
  {
    set(a_static_lifetime, val);
  }

  void tag(const irep_idt &val)
  {
    set(a_tag, val);
  }

  void theorem(bool val)
  {
    set(a_theorem, val);
  }

  void cmt_type(const irept &val)
  {
    set(a_cmt_type, val);
  }

  void type_id(unsigned int val)
  {
    set(a_type_id, val);
  }

  void cmt_volatile(bool val)
  {
    set(a_cmt_volatile, val);
  }

  void zero_initializer(bool val)
  {
    set(a_zero_initializer, val);
  }

  void components(const irept &val)
  {
    set(s_components, val);
  }

  void offsetof_type(const irept &val)
  {
    set(s_offsetof_type, val);
  }

  void declaration_type(const irept &val)
  {
    set(s_declaration_type, val);
  }

  void bv(const irept &val)
  {
    set(s_bv, val);
  }

  void initializer(const irept &val)
  {
    set(s_initializer, val);
  }

  void labels(const irept &val)
  {
    set(s_labels, val);
  }

  void symvalue(const irept &val)
  {
    set(s_symvalue, val);
  }

  void member_irep(const irept &val)
  {
    set(s_member, val);
  }

  void return_type(const irept &val)
  {
    set(s_return_type, val);
  }

  void variables(const irept &val)
  {
    set(s_variables, val);
  }

  void targets(const irept &val)
  {
    set(s_targets, val);
  }

  bool is_address_of() const
  {
    return id() == id_address_of;
  }
  bool is_and() const
  {
    return id() == id_and;
  }
  bool is_or() const
  {
    return id() == id_or;
  }
  bool is_array() const
  {
    return id() == id_array;
  }
  bool is_bool() const
  {
    return id() == id_bool;
  }
  bool is_code() const
  {
    return id() == id_code;
  }
  bool is_function_call() const
  {
    return is_code() && statement() == "function_call";
  }
  bool is_constant() const
  {
    return id() == id_constant;
  }
  bool is_dereference() const
  {
    return id() == id_dereference;
  }
  bool is_empty() const
  {
    return id() == id_empty;
  }
  bool is_fixedbv() const
  {
    return id() == id_fixedbv;
  }
  bool is_floatbv() const
  {
    return id() == id_floatbv;
  }
  bool is_incomplete_array() const
  {
    return id() == id_incomplete_array;
  }
  bool is_index() const
  {
    return id() == id_index;
  }
  bool is_member() const
  {
    return id() == id_member;
  }
  bool is_pointer() const
  {
    return id() == id_pointer;
  }
  bool is_signedbv() const
  {
    return id() == id_signedbv;
  }
  bool is_struct() const
  {
    return id() == id_struct;
  }
  bool is_symbol() const
  {
    return id() == id_symbol;
  }
  bool is_typecast() const
  {
    return id() == id_typecast;
  }
  bool is_union() const
  {
    return id() == id_union;
  }
  bool is_unsignedbv() const
  {
    return id() == id_unsignedbv;
  }
  bool is_vector() const
  {
    return id() == id_vector;
  }
  friend bool operator==(const irept &i1, const irept &i2);

  friend bool operator!=(const irept &i1, const irept &i2)
  {
    return !(i1 == i2);
  }

  friend std::ostream &operator<<(std::ostream &out, const irept &irep);

  std::string to_string() const;

  void swap(irept &irep)
  {
    std::swap(irep.data, data);
  }

  friend bool operator<(const irept &i1, const irept &i2);
  friend bool ordering(const irept &i1, const irept &i2);

  int compare(const irept &i) const;

  void clear();

  void make_nil()
  {
    clear();
    id("nil");
  }

  subt &get_sub()
  {
    return write().sub;
  } // DANGEROUS
  const subt &get_sub() const
  {
    return read().sub;
  }
  named_subt &get_named_sub()
  {
    return write().named_sub;
  } // DANGEROUS
  const named_subt &get_named_sub() const
  {
    return read().named_sub;
  }
  named_subt &get_comments()
  {
    return write().comments;
  } // DANGEROUS
  const named_subt &get_comments() const
  {
    return read().comments;
  }

  size_t hash() const;
  size_t full_hash() const;

  friend bool full_eq(const irept &a, const irept &b);

  std::string pretty(unsigned indent = 0) const;

protected:
  static bool is_comment(const irep_idt &name)
  {
    return !name.empty() && name[0] == '#';
  }

public:
  static const irep_idt s_type, s_arguments, s_components;
  static const irep_idt s_return_type, s_body, s_member, s_labels;
  static const irep_idt s_bv, s_targets, s_variables;
  static const irep_idt s_initializer, s_declaration_type, s_decl_value;
  static const irep_idt s_symvalue, s_cmt_location, s_decl_ident;
  static const irep_idt s_elements, s_offsetof_type;
  static const irep_idt a_width, a_name, a_statement, a_identifier, a_comp_name;
  static const irep_idt a_tag, a_from, a_file, a_line, a_function, a_column;
  static const irep_idt a_access, a_destination, a_base_name, a_comment,
    a_event;
  static const irep_idt a_literal, a_loopid, a_mode, a_module;
  static const irep_idt a_pretty_name, a_property, a_size, a_integer_bits, a_to;
  static const irep_idt a_failed_symbol, a_dynamic, a_cmt_base_name, a_id_class;
  static const irep_idt a_cmt_identifier, a_cformat, a_cmt_width, a_axiom;
  static const irep_idt a_member_name, a_cpp_type;
  static const irep_idt a_cmt_constant, a_default;
  static const irep_idt a_ellipsis, a_explicit, a_file_local;
  static const irep_idt a_hex_or_oct, a_hide, a_implicit, a_incomplete;
  static const irep_idt a_initialization, a_inlined, a_invalid_object;
  static const irep_idt a_is_parameter, a_is_expression;
  static const irep_idt a_is_extern, a_is_macro, a_is_thread_local;
  static const irep_idt a_is_type;
  static const irep_idt a_lvalue, a_reference, a_static_lifetime, a_theorem;
  static const irep_idt a_cmt_unsigned, a_user_provided, a_cmt_volatile;
  static const irep_idt a_zero_initializer, a_restricted, a_flavor;
  static const irep_idt a_code, a_component;
  static const irep_idt a_end_location, a_guard, a_label, a_lhs, a_location;
  static const irep_idt a_object_type, a_cmt_size, a_cmt, a_type_id;
  static const irep_idt a_cmt_type;
  // annotation for typecasting derived class `this` to base class type
  static const irep_idt a_derived_this_arg, a_base_ctor_derived;
  /*
   * annotation to indicate whether virtual pointer(vptr) has been initialized
   * in contrustor This is used by implicit IR generation in adjuster
   */
  static const irep_idt a_need_vptr_init;

  static const irep_idt id_address_of, id_and, id_or, id_array, id_bool,
    id_code;
  static const irep_idt id_constant, id_dereference, id_empty, id_fixedbv;
  static const irep_idt id_floatbv, id_incomplete_array, id_index, id_member;
  static const irep_idt id_not, id_notequal, id_pointer, id_signedbv;
  static const irep_idt id_struct, id_symbol, id_typecast, id_union;
  static const irep_idt id_unsignedbv, id_vector;

  class dt
  {
  public:
#ifdef SHARING
    std::atomic<unsigned> ref_count;
#endif

    irep_idt data;

    named_subt named_sub;
    named_subt comments;
    subt sub;

    void clear()
    {
      data.clear();
      sub.clear();
      named_sub.clear();
      comments.clear();
    }

    void swap(dt &d)
    {
      d.data.swap(data);
      d.sub.swap(sub);
      d.named_sub.swap(named_sub);
      d.comments.swap(comments);
    }

#ifdef SHARING
    dt() : ref_count(1)
    {
    }
    dt(const irept::dt &other)
      : ref_count(1),
        data(other.data),
        named_sub(other.named_sub),
        comments(other.comments),
        sub(other.sub)
    {
    }
#else
    dt()
    {
    }
#endif
  };

protected:
#ifdef SHARING
  dt *data;

  void remove_ref(dt *old_data);

  const dt &read() const;

  dt &write()
  {
    detatch();
    return *data;
  }

  void detatch();
#else
  dt data;

  inline const dt &read() const
  {
    return data;
  }

  inline dt &write()
  {
    return data;
  }
#endif
};

extern inline const std::string &id2string(const irep_idt &d)
{
  return d.as_string();
}

extern inline const std::string &name2string(const irep_idt &n)
{
  return n.as_string();
}

struct irep_hash
{
  size_t operator()(const irept &irep) const
  {
    return irep.hash();
  }
  bool operator()(const irept &i1, const irept &i2) const
  {
    return i1.hash() < i2.hash();
  }
};

struct irep_full_hash
{
  size_t operator()(const irept &irep) const
  {
    return irep.full_hash();
  }
};

struct irep_full_eq
{
  bool operator()(const irept &i1, const irept &i2) const
  {
    return full_eq(i1, i2);
  }
};

const irept &get_nil_irep();

#endif
