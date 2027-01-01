#ifndef CPROVER_GOTO_SYMEX_WITNESSES_H
#define CPROVER_GOTO_SYMEX_WITNESSES_H

#include <boost/property_tree/xml_parser.hpp>
#include <util/symtab/namespace.h>
#include <irep2/irep2.h>
#include <langapi/language_util.h>
#include <goto-symex/trace/goto_trace.h>
#include <goto-symex/equation/symex_target_equation.h>
#include <goto-symex/waypoint.h>
#include <optional>
#include <string>
#include <regex>
#include <vector>
#include <big-int/bigint.hh>
#include <yaml-cpp/yaml.h>

typedef boost::property_tree::ptree xmlnodet;

class nodet
{
private:
  static BigInt _id;

public:
  std::string id;
  bool entry = false;
  bool sink = false;
  bool violation = false;
  bool cycle_head = false;
  std::string invariant;
  std::string invariant_scope;
  std::string cwe; // comma-separated CWE list (e.g. "CWE-476, CWE-125")
  nodet(void)
  {
    id = "N" + integer2string(_id);
    _id += 1;
  }
};

class edget
{
private:
  static BigInt _id;

public:
  std::string id;
  std::string assumption;
  std::string assumption_scope;
  std::string assumption_resultfunction;
  std::string enter_function;
  std::string return_from_function;
  std::string thread_id;
  std::string create_thread;
  std::string origin_file;
  BigInt start_line = c_nonset;
  BigInt end_line = c_nonset;
  BigInt start_offset = c_nonset;
  BigInt end_offset = c_nonset;
  bool control = false;
  bool enter_loop_head = false;
  nodet *from_node;
  nodet *to_node;
  edget(void)
  {
    id = "E" + integer2string(_id);
    _id += 1;
    from_node = NULL;
    to_node = NULL;
  }
  edget(nodet *from_node, nodet *to_node)
  {
    id = "E" + integer2string(_id);
    _id += 1;
    this->from_node = from_node;
    this->to_node = to_node;
  }
};

class invariant
{
public:
  enum Type
  {
    loop_invariant,
    loop_transition_invariant,
    location_invariant,
    location_transition_invariant,
    unknown
  };

  Type type = unknown;
  std::string file;
  std::string value;
  std::string format;
  BigInt line = c_nonset;
  BigInt column = c_nonset;
  std::string function;
};

class grapht
{
private:
  std::vector<BigInt> threads;
  void create_initial_edge();

public:
  enum typet
  {
    VIOLATION,
    CORRECTNESS
  };
  typet witness_type;
  std::string verified_file;
  std::vector<edget> edges;
  /// Whether the violated claim is an invalid dereference or free.
  bool invalid_memory_access = false;
  grapht(typet t)
  {
    witness_type = t;
    create_initial_edge();
  }
  /// Generate the GraphML witness. The output path is taken from
  /// `options["witness-output-graphml"]` unless @p output_path_override
  /// is non-empty, in which case the override wins. Used by
  /// --all-witnesses to fan out per-witness filenames without
  /// mutating the global option (which would race under
  /// --parallel-solving).
  void generate_graphml(
    optionst &options,
    const std::string &output_path_override = "");
  void check_create_new_thread(BigInt thread_id, nodet *prev_node);
};

class yamlt
{
public:
  enum typet
  {
    VIOLATION,
    CORRECTNESS
  };
  typet witness_type;
  std::string verified_file;
  std::vector<waypoint> segments;
  /// The earlier of two racing accesses; written beside the last waypoint
  /// in a final segment of two targets, as a no-data-race witness requires.
  std::optional<waypoint> racing_target;
  /// Whether the waypoints carry thread IDs, registered by function_enter
  /// waypoints on the thread-creating calls.
  bool thread_ids = false;
  std::vector<invariant> invariants;
  /// Whether the violated claim is an invalid dereference or free.
  bool invalid_memory_access = false;

  yamlt(typet t)
  {
    witness_type = t;
  }
  /// Generate the YAML witness. The output path is taken from
  /// `options["witness-output-yaml"]` unless @p output_path_override
  /// is non-empty.
  void generate_yaml(
    optionst &options,
    const std::string &output_path_override = "");
};

/**
 * Create a GraphML node, which is the most external
 * one and includes graph, edges, and nodes.
 */
void create_graphml(xmlnodet &graphml);

/// Whether a violated claim with this comment is an invalid dereference or
/// free, i.e. a valid-deref or valid-free violation; a leak is not one.
bool is_invalid_memory_access(const std::string &comment);

/**
 * Create a violation graph node.
 *
 * This node contains all edges and vertexes
 * of the GraphML requested by SVCOMP.
 */
void create_violation_graph_node(
  std::string &verifiedfile,
  optionst &options,
  xmlnodet &graphnode,
  bool invalid_memory_access);

/**
 * Create a correctness graph node.
 *
 * See create_violation_graph_node().
 */
void create_correctness_graph_node(
  std::string &verifiedfile,
  optionst &options,
  xmlnodet &graphnode);

void create_correctness_yaml_emitter(
  std::string &verifiedfile,
  optionst &options,
  YAML::Emitter &root);

void create_violation_yaml_emitter(
  std::string &verifiedfile,
  optionst &options,
  YAML::Emitter &root,
  const std::string &format_version,
  bool invalid_memory_access);

/// @p any_thread writes `thread_id: any`, which format 2.4 allows only on a
/// target waypoint.
void create_waypoint(
  const waypoint &wp,
  YAML::Emitter &waypoint,
  bool any_thread = false);
void create_invariant(const invariant &inv, YAML::Emitter &out);

/**
 * Create a edge node.
 *
 * This node contains information about
 * lines, offsets, assumptions, invariants, and etc.
 */
void create_edge_node(edget &edge, xmlnodet &edgenode);

/**
 * Create a node node.
 */
void create_node_node(nodet &node, xmlnodet &nodenode);

/**
 * This function checks if the current counterexample step
 * is valid for the GraphML. A priori, ESBMC only prints steps
 * from the original program (i.e., internals and built-in
 * are excluded).
 */
bool is_valid_witness_step(const namespacet &ns, const goto_trace_stept &step);

/**
 * If the current step is an assignment, this function
 * will return the lhs and rhs formated in a way expected
 * by the assumption field.
 */
std::string
get_formated_assignment(const namespacet &ns, const goto_trace_stept &step);

/**
 * Clear an assumption a witness validator would reject: one naming an
 * ESBMC-internal object, or spelling anything but a C scalar expression.
 */
void check_replace_invalid_assignment(std::string &assignment);

/// The ')' of the __VERIFIER_nondet_*() call starting at @p call, read from
/// the source; nullopt when the text there is not such a call. A YAML
/// function_return waypoint sits on it (#9881).
std::optional<locationt> nondet_call_rparen(const locationt &call);

/// The ')' closing the call whose callee name starts at @p call, read from
/// the source; nullopt when the text there is not such a call. A YAML
/// function_enter waypoint sits on it.
std::optional<locationt> call_rparen(const locationt &call);

BigInt get_line_number(
  const std::string &verified_file,
  BigInt relative_line_number,
  optionst &options);

int generate_sha256_hash_for_file(const char *path, std::string &output);

/// A check raised in a controlling expression, a return expression or an
/// initialiser carries the location of the enclosing statement or
/// declaration. A target waypoint sits on the first character of the full
/// expression instead (Witness-Format.md, "Target"), so read its start from
/// the source; @p loc unchanged when it does not start such a construct.
locationt full_expression_start(const locationt &loc);

std::string
get_invariant(std::string verified_file, BigInt line_number, optionst &options);

/// Returns true if any sub-expression of expr is a nondet symbol.
/// Handles compound expressions (arithmetic, bitwise, casts, etc.) by walking
/// every operand via the generic get_sub_expr interface.
bool find_nondet_in_expr(const expr2tc &expr);

/// This generates test-cases as described in:
/// https://gitlab.com/sosy-lab/test-comp/test-format/-/tree/main/
void generate_testcase_metadata();
void generate_testcase(
  const std::string &file_name,
  const symex_target_equationt &target,
  smt_convt &smt_conv);

/// Helper structure for collected nondet values
struct collected_nondet_value
{
  std::string symbol_name; // e.g., "nondet$symex::nondet3"
  expr2tc symbol_expr;     // The (renamed) symbol2tc as it appears in the SSA
  expr2tc value_expr;      // The concrete value expression
  type2tc type;            // The type
  // Whether the run depends on padding, so that inputs may differ there only.
  bool padding_read = false;
  // That each pointer in symbol_expr is the one in value_expr; set by
  // collect_enumeration_inputs.
  std::vector<expr2tc> same_pointers;
};

/// Collect all nondet values from SSA. `harness_inputs_only` drops the
/// nondet values of uninitialised locals, which a test harness cannot feed.
std::vector<collected_nondet_value> collect_nondet_values(
  const symex_target_equationt &target,
  smt_convt &smt_conv,
  bool harness_inputs_only = false);

/// The inputs --all-witnesses blocks, in call order: collect_nondet_values
/// plus every nondet an on-trace assume or assert outside library sources
/// reads directly, then the uninitialised_heap_reads.
std::vector<collected_nondet_value> collect_enumeration_inputs(
  const symex_target_equationt &target,
  smt_convt &smt_conv);

/// Build a blocking clause that excludes the given input tuple from future
/// solver queries: NOT (sym_1 == val_1 AND sym_2 == val_2 AND ...).
///
/// Used by --all-witnesses to enumerate distinct input vectors that violate
/// the same property without re-encoding the SMT instance: assert the
/// returned expression on the active solver, then re-call dec_solve().
///
/// Returns a literal `false` expression when @p nondets is empty (forces
/// UNSAT on re-solve so the caller's enumeration loop terminates cleanly).
expr2tc make_blocking_expr(const std::vector<collected_nondet_value> &nondets);

#endif