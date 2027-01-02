#include "irep2/irep2_expr.h"
#include <goto-symex/witness/heap_reads.h>
#include <goto-symex/witness/witnesses.h>
#include <util/base/filesystem.h>
#include <ac_config.h>
#include <boost/property_tree/ptree.hpp>
#include <cctype>
#include <cstring>
#include <fstream>
#include <optional>
#include <regex>
#include <unordered_map>
#include <langapi/languages.h>
#include <irep2/irep2.h>
#include <solvers/smt/smt_conv.h>
#include <util/base/picosha2.h>
#include <util/base/prefix.h>
#include <util/irep/pad_names.h>
#include <boost/date_time/posix_time/posix_time.hpp>

#include <boost/version.hpp>
#include <boost/uuid/uuid.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>

typedef boost::property_tree::ptree xmlnodet;

BigInt nodet::_id = 0;
BigInt edget::_id = 0;

void grapht::generate_graphml(
  optionst &options,
  const std::string &output_path_override)
{
  xmlnodet graphml_node;
  create_graphml(graphml_node);

  xmlnodet graph_node;
  if (this->witness_type == grapht::VIOLATION)
    create_violation_graph_node(
      this->verified_file, options, graph_node, this->invalid_memory_access);
  else
    create_correctness_graph_node(this->verified_file, options, graph_node);

  nodet *prev_node = nullptr;
  for (auto &current_edge : this->edges)
  {
    if (prev_node == nullptr || prev_node != current_edge.from_node)
    {
      xmlnodet from_node_node;
      create_node_node(*current_edge.from_node, from_node_node);
      graph_node.add_child("node", from_node_node);
    }
    xmlnodet to_node_node;
    create_node_node(*current_edge.to_node, to_node_node);
    graph_node.add_child("node", to_node_node);
    xmlnodet edge_node;
    create_edge_node(current_edge, edge_node);
    graph_node.add_child("edge", edge_node);
    prev_node = current_edge.to_node;
  }
  graphml_node.add_child("graphml.graph", graph_node);

#if (BOOST_VERSION >= 105700)
  boost::property_tree::xml_writer_settings<std::string> settings(' ', 2);
#else
  boost::property_tree::xml_writer_settings<char> settings(' ', 2);
#endif

  std::string witness_output = output_path_override.empty()
                                 ? options.get_option("witness-output-graphml")
                                 : output_path_override;
  if (witness_output == "-")
    boost::property_tree::write_xml(std::cout, graphml_node, settings);
  else
    boost::property_tree::write_xml(
      witness_output, graphml_node, std::locale(), settings);
}

void grapht::check_create_new_thread(BigInt thread_id, nodet *prev_node)
{
  if (
    std::find(std::begin(this->threads), std::end(this->threads), thread_id) ==
    std::end(this->threads))
  {
    this->threads.push_back(thread_id);
    nodet *new_node = new nodet();
    edget *new_edge = new edget();
    new_edge->create_thread = integer2string(thread_id);
    new_edge->from_node = prev_node;
    new_edge->to_node = new_node;
    this->edges.push_back(*new_edge);
    prev_node = new_node;
  }
}

void grapht::create_initial_edge()
{
  nodet *first_node = new nodet();
  first_node->entry = true;
  nodet *initial_node = new nodet();
  ;
  edget first_edge(first_node, initial_node);
  first_edge.enter_function = "main";
  first_edge.create_thread = std::to_string(0);
  this->threads.emplace_back(0);
  this->edges.push_back(first_edge);
}

void yamlt::generate_yaml(
  optionst &options,
  const std::string &output_path_override)
{
  YAML::Emitter yaml_emitter;
  /* An absent thread_id means thread 0, so the two racing targets would both
     claim the main thread. Format 2.4 is the first to allow `thread_id: any`
     on a target (#10747), 2.2 the first to allow a number, and 2.1 has no
     thread_id at all. CPAchecker parses no version above 2.2 (#12413). */
  if (this->witness_type == yamlt::VIOLATION)
    create_violation_yaml_emitter(
      this->verified_file,
      options,
      yaml_emitter,
      racing_target ? "2.4"
      : thread_ids  ? "2.2"
                    : "2.1",
      this->invalid_memory_access);
  else
    create_correctness_yaml_emitter(this->verified_file, options, yaml_emitter);

  yaml_emitter << YAML::Key << "content" << YAML::Value << YAML::BeginSeq;

  if (!this->segments.empty())
  {
    for (auto &waypoint : this->segments)
    {
      yaml_emitter << YAML::BeginMap;
      yaml_emitter << YAML::Key << "segment" << YAML::Value << YAML::BeginSeq;

      const bool race_segment =
        racing_target && &waypoint == &this->segments.back();
      create_waypoint(waypoint, yaml_emitter, race_segment);
      if (race_segment)
        create_waypoint(*racing_target, yaml_emitter, true);

      yaml_emitter << YAML::EndSeq;
      yaml_emitter << YAML::EndMap;
    }
  }

  for (const invariant &inv : this->invariants)
    create_invariant(inv, yaml_emitter);

  yaml_emitter << YAML::EndSeq;

  yaml_emitter << YAML::EndMap;
  yaml_emitter << YAML::EndSeq;

  const std::string witness_output =
    output_path_override.empty() ? options.get_option("witness-output-yaml")
                                 : output_path_override;
  if (witness_output == "-")
    std::cout << yaml_emitter.c_str() << std::endl;
  else
  {
    std::ofstream fout(witness_output);
    fout << yaml_emitter.c_str() << "\n";
  }
}

int generate_sha256_hash_for_file(const char *path, std::string &output)
{
  FILE *file = fopen(path, "rb");
  if (!file)
    return -1;

  const size_t bufSize = 32768;
  char *buffer = static_cast<char *>(alloca(bufSize));

  picosha2::hash256_one_by_one hasher;
  hasher.init();

  size_t bytesRead = 0;
  while ((bytesRead = fread(buffer, 1, bufSize, file)))
    hasher.process(buffer, buffer + bytesRead);

  hasher.finish();
  output = picosha2::get_hash_hex_string(hasher);

  fclose(file);
  return 0;
}

std::string trim(const std::string &str)
{
  const std::string whitespace_characters = " \t\r\n";
  size_t first_non_whitespace = str.find_first_not_of(whitespace_characters);
  if (first_non_whitespace == std::string::npos)
    return "";
  size_t last_non_whitespace = str.find_last_not_of(whitespace_characters);
  size_t length = last_non_whitespace - first_non_whitespace + 1;
  return str.substr(first_non_whitespace, length);
}

void create_waypoint(
  const waypoint &wp,
  YAML::Emitter &waypoint,
  bool any_thread)
{
  waypoint << YAML::BeginMap;
  waypoint << YAML::Key << "waypoint" << YAML::Value << YAML::BeginMap;

  if (wp.type == waypoint::target)
    waypoint << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
             << "target";
  else if (wp.type == waypoint::assumption)
    waypoint << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
             << "assumption";
  else if (wp.type == waypoint::function_enter)
    waypoint << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
             << "function_enter";
  else if (wp.type == waypoint::function_return)
    waypoint << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
             << "function_return";
  else if (wp.type == waypoint::branching)
    waypoint << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
             << "branching";

  waypoint << YAML::Key << "action" << YAML::Value << YAML::DoubleQuoted
           << (wp.action == waypoint::cycle ? "cycle" : "follow");

  if (wp.type == waypoint::assumption)
  {
    waypoint << YAML::Key << "constraint" << YAML::Value << YAML::BeginMap;
    waypoint << YAML::Key << "value" << YAML::Value << YAML::DoubleQuoted
             << wp.value;
    waypoint << YAML::Key << "format" << YAML::Value << YAML::DoubleQuoted
             << "c_expression";
    waypoint << YAML::EndMap;
  }
  else if (wp.type == waypoint::function_return)
  {
    // Format 2.1 requires ext_c_expression (or acsl_expression) here, unlike
    // the other waypoints; witnesslint rejects c_expression (#9687).
    waypoint << YAML::Key << "constraint" << YAML::Value << YAML::BeginMap;
    waypoint << YAML::Key << "value" << YAML::Value << YAML::DoubleQuoted
             << wp.value;
    waypoint << YAML::Key << "format" << YAML::Value << YAML::DoubleQuoted
             << "ext_c_expression";
    waypoint << YAML::EndMap;
  }
  else if (wp.type == waypoint::branching)
  {
    waypoint << YAML::Key << "constraint" << YAML::Value << YAML::BeginMap;
    waypoint << YAML::Key << "value" << YAML::Value << YAML::DoubleQuoted
             << wp.value;
    waypoint << YAML::EndMap;
  }

  waypoint << YAML::Key << "location" << YAML::Value << YAML::BeginMap;
  waypoint << YAML::Key << "file_name" << YAML::Value << YAML::DoubleQuoted
           << wp.file;
  waypoint << YAML::Key << "line" << YAML::Value << integer2string(wp.line);

  waypoint << YAML::Key << "column" << YAML::Value << integer2string(wp.column);

  waypoint << YAML::Key << "function" << YAML::Value << YAML::DoubleQuoted
           << wp.function;
  waypoint << YAML::EndMap;

  if (any_thread)
    waypoint << YAML::Key << "thread_id" << YAML::Value << "any";
  else if (wp.thread_nr != 0)
    waypoint << YAML::Key << "thread_id" << YAML::Value << wp.thread_nr;

  waypoint << YAML::EndMap;
  waypoint << YAML::EndMap;
}

void create_invariant(const invariant &inv, YAML::Emitter &out)
{
  static const char *const type_names[] = {
    "loop_invariant",
    "loop_transition_invariant",
    "location_invariant",
    "location_transition_invariant"};
  assert(inv.type != invariant::unknown);
  out << YAML::BeginMap;
  out << YAML::Key << "invariant" << YAML::Value << YAML::BeginMap;
  out << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted
      << type_names[inv.type];
  out << YAML::Key << "location" << YAML::Value << YAML::BeginMap;
  out << YAML::Key << "file_name" << YAML::Value << YAML::DoubleQuoted
      << inv.file;
  out << YAML::Key << "line" << YAML::Value << integer2string(inv.line);
  out << YAML::Key << "column" << YAML::Value << integer2string(inv.column);
  out << YAML::Key << "function" << YAML::Value << YAML::DoubleQuoted
      << inv.function;
  out << YAML::EndMap;
  out << YAML::Key << "value" << YAML::Value << YAML::DoubleQuoted << inv.value;
  out << YAML::Key << "format" << YAML::Value << YAML::DoubleQuoted
      << inv.format;
  out << YAML::EndMap;
  out << YAML::EndMap;
}

void create_node_node(nodet &node, xmlnodet &nodenode)
{
  nodenode.add("<xmlattr>.id", node.id);
  if (node.violation)
  {
    xmlnodet data_violation;
    data_violation.add("<xmlattr>.key", "violation");
    data_violation.put_value("true");
    nodenode.add_child("data", data_violation);
  }
  if (!node.cwe.empty())
  {
    xmlnodet data_cwe;
    data_cwe.add("<xmlattr>.key", "cwe");
    data_cwe.put_value(node.cwe);
    nodenode.add_child("data", data_cwe);
  }
  if (node.sink)
  {
    xmlnodet data_sink;
    data_sink.add("<xmlattr>.key", "sink");
    data_sink.put_value("true");
    nodenode.add_child("data", data_sink);
  }
  if (node.entry)
  {
    xmlnodet data_entry;
    data_entry.add("<xmlattr>.key", "entry");
    data_entry.put_value("true");
    nodenode.add_child("data", data_entry);
  }
  if (node.cycle_head)
  {
    xmlnodet data_cycle_head;
    data_cycle_head.add("<xmlattr>.key", "cyclehead");
    data_cycle_head.put_value("true");
    nodenode.add_child("data", data_cycle_head);
  }
  if (!node.invariant.empty())
  {
    xmlnodet data_invariant;
    data_invariant.add("<xmlattr>.key", "invariant");
    data_invariant.put_value(node.invariant);
    nodenode.add_child("data", data_invariant);
  }
  if (!node.invariant_scope.empty())
  {
    xmlnodet data_invariant;
    data_invariant.add("<xmlattr>.key", "invariant.scope");
    data_invariant.put_value(node.invariant_scope);
    nodenode.add_child("data", data_invariant);
  }
}

void create_edge_node(edget &edge, xmlnodet &edgenode)
{
  edgenode.add("<xmlattr>.id", edge.id);
  edgenode.add("<xmlattr>.source", edge.from_node->id);
  edgenode.add("<xmlattr>.target", edge.to_node->id);
  if (!edge.origin_file.empty())
  {
    xmlnodet data_originFileName;
    data_originFileName.add("<xmlattr>.key", "originfile");
    data_originFileName.put_value(edge.origin_file);
    edgenode.add_child("data", data_originFileName);
  }
  if (edge.start_line != c_nonset)
  {
    xmlnodet data_lineNumberInOrigin;
    data_lineNumberInOrigin.add("<xmlattr>.key", "startline");
    data_lineNumberInOrigin.put_value(integer2string(edge.start_line));
    edgenode.add_child("data", data_lineNumberInOrigin);
  }
  if (edge.end_line != c_nonset)
  {
    xmlnodet data_endLine;
    data_endLine.add("<xmlattr>.key", "endline");
    data_endLine.put_value(integer2string(edge.end_line));
    edgenode.add_child("data", data_endLine);
  }
  if (edge.start_offset != c_nonset)
  {
    xmlnodet data_startoffset;
    data_startoffset.add("<xmlattr>.key", "startoffset");
    data_startoffset.put_value(integer2string(edge.start_offset));
    edgenode.add_child("data", data_startoffset);
  }
  if (edge.end_offset != c_nonset)
  {
    xmlnodet data_endoffset;
    data_endoffset.add("<xmlattr>.key", "endoffset");
    data_endoffset.put_value(integer2string(edge.end_offset));
    edgenode.add_child("data", data_endoffset);
  }
  if (!edge.return_from_function.empty())
  {
    xmlnodet data_returnFromFunction;
    data_returnFromFunction.add("<xmlattr>.key", "returnFromFunction");
    data_returnFromFunction.put_value(edge.return_from_function);
    edgenode.add_child("data", data_returnFromFunction);
  }
  if (!edge.enter_function.empty())
  {
    xmlnodet data_enterFunction;
    data_enterFunction.add("<xmlattr>.key", "enterFunction");
    data_enterFunction.put_value(edge.enter_function);
    edgenode.add_child("data", data_enterFunction);
  }
  if (!edge.assumption.empty())
  {
    xmlnodet data_assumption;
    data_assumption.add("<xmlattr>.key", "assumption");
    data_assumption.put_value(edge.assumption);
    edgenode.add_child("data", data_assumption);
  }
  if (!edge.assumption_scope.empty())
  {
    xmlnodet data_assumptionScope;
    data_assumptionScope.add("<xmlattr>.key", "assumption.scope");
    data_assumptionScope.put_value(edge.assumption_scope);
    edgenode.add_child("data", data_assumptionScope);
  }
  if (!edge.thread_id.empty())
  {
    xmlnodet data_thread_id;
    data_thread_id.add("<xmlattr>.key", "threadId");
    data_thread_id.put_value(edge.thread_id);
    edgenode.add_child("data", data_thread_id);
  }
  if (!edge.create_thread.empty())
  {
    xmlnodet data_create_thread;
    data_create_thread.add("<xmlattr>.key", "createThread");
    data_create_thread.put_value(edge.create_thread);
    edgenode.add_child("data", data_create_thread);
  }
}

void create_graphml(xmlnodet &graphml)
{
  graphml.add(
    "graphml.<xmlattr>.xmlns", "http://graphml.graphdrawing.org/xmlns");
  graphml.add(
    "graphml.<xmlattr>.xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance");

  xmlnodet frontier_node;
  frontier_node.add("<xmlattr>.id", "frontier");
  frontier_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "isFrontierNode");
  frontier_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "boolean");
  frontier_node.add("<xmlattr>.for", "node");
  xmlnodet frontier_default_node;
  frontier_default_node.put_value("false");
  frontier_node.add_child("default", frontier_default_node);
  graphml.add_child("graphml.key", frontier_node);

  xmlnodet cwe_node;
  cwe_node.add("<xmlattr>.id", "cwe");
  cwe_node.put(xmlnodet::path_type("<xmlattr>|attr.name", '|'), "cwe");
  cwe_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  cwe_node.add("<xmlattr>.for", "node");
  graphml.add_child("graphml.key", cwe_node);

  xmlnodet violation_node;
  violation_node.add("<xmlattr>.id", "violation");
  violation_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "isViolationNode");
  violation_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "boolean");
  violation_node.add("<xmlattr>.for", "node");
  xmlnodet violation_default_node;
  violation_default_node.put_value("false");
  violation_node.add_child("default", violation_default_node);
  graphml.add_child("graphml.key", violation_node);

  xmlnodet entry_node;
  entry_node.add("<xmlattr>.id", "entry");
  entry_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "isEntryNode");
  entry_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "boolean");
  entry_node.add("<xmlattr>.for", "node");
  xmlnodet entry_default_node;
  entry_default_node.put_value("false");
  entry_node.add_child("default", entry_default_node);
  graphml.add_child("graphml.key", entry_node);

  xmlnodet sink_node;
  sink_node.add("<xmlattr>.id", "sink");
  sink_node.put(xmlnodet::path_type("<xmlattr>|attr.name", '|'), "isSinkNode");
  sink_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "boolean");
  sink_node.add("<xmlattr>.for", "node");
  xmlnodet sink_default_node;
  sink_default_node.put_value("false");
  sink_node.add_child("default", sink_default_node);
  graphml.add_child("graphml.key", sink_node);

  xmlnodet cycle_head_node;
  cycle_head_node.add("<xmlattr>.id", "cyclehead");
  cycle_head_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "cyclehead");
  cycle_head_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "boolean");
  cycle_head_node.add("<xmlattr>.for", "node");
  xmlnodet cycle_head_default_node;
  cycle_head_default_node.put_value("false");
  cycle_head_node.add_child("default", cycle_head_default_node);
  graphml.add_child("graphml.key", cycle_head_node);

  xmlnodet source_code_lang_node;
  source_code_lang_node.add("<xmlattr>.id", "sourcecodelang");
  source_code_lang_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "sourcecodeLanguage");
  source_code_lang_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  source_code_lang_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", source_code_lang_node);

  xmlnodet program_file_node;
  program_file_node.add("<xmlattr>.id", "programfile");
  program_file_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "programfile");
  program_file_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  program_file_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", program_file_node);

  xmlnodet program_hash_node;
  program_hash_node.add("<xmlattr>.id", "programhash");
  program_hash_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "programhash");
  program_hash_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  program_hash_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", program_hash_node);

  xmlnodet creation_time_node;
  creation_time_node.add("<xmlattr>.id", "creationtime");
  creation_time_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "creationtime");
  creation_time_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  creation_time_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", creation_time_node);

  xmlnodet specification_node;
  specification_node.add("<xmlattr>.id", "specification");
  specification_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "specification");
  specification_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  specification_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", specification_node);

  xmlnodet architecture_node;
  architecture_node.add("<xmlattr>.id", "architecture");
  architecture_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "architecture");
  architecture_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  architecture_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", architecture_node);

  xmlnodet producer_node;
  producer_node.add("<xmlattr>.id", "producer");
  producer_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "producer");
  producer_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  producer_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", producer_node);

  xmlnodet source_code_node;
  source_code_node.add("<xmlattr>.id", "sourcecode");
  source_code_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "sourcecode");
  source_code_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  source_code_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", source_code_node);

  /* README-GraphML.md defines no per-edge origin-file key: programfile is
     graph-level, so a conforming validator ignores this and still resolves
     startline against programfile. Emitted anyway because it is the only place
     a consumer can learn which file a step came from, and the edges it appears
     on were unmatchable either way. */
  xmlnodet origin_file_node;
  origin_file_node.add("<xmlattr>.id", "originfile");
  origin_file_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "originFileName");
  origin_file_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  origin_file_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", origin_file_node);

  xmlnodet start_line_node;
  start_line_node.add("<xmlattr>.id", "startline");
  start_line_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "startline");
  start_line_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "int");
  start_line_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", start_line_node);

  xmlnodet start_offset_node;
  start_offset_node.add("<xmlattr>.id", "startoffset");
  start_offset_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "startoffset");
  start_offset_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "int");
  start_offset_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", start_offset_node);

  xmlnodet control_node;
  control_node.add("<xmlattr>.id", "control");
  control_node.put(xmlnodet::path_type("<xmlattr>|attr.name", '|'), "control");
  control_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  control_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", control_node);

  xmlnodet invariant_node;
  invariant_node.add("<xmlattr>.id", "invariant");
  invariant_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "invariant");
  invariant_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  invariant_node.add("<xmlattr>.for", "node");
  graphml.add_child("graphml.key", invariant_node);

  xmlnodet invariant_scope_node;
  invariant_scope_node.add("<xmlattr>.id", "invariant.scope");
  invariant_scope_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "invariant.scope");
  invariant_scope_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  invariant_scope_node.add("<xmlattr>.for", "node");
  graphml.add_child("graphml.key", invariant_scope_node);

  xmlnodet assumption_node;
  assumption_node.add("<xmlattr>.id", "assumption");
  assumption_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "assumption");
  assumption_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  assumption_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", assumption_node);

  xmlnodet assumption_scope_node;
  assumption_scope_node.add("<xmlattr>.id", "assumption.scope");
  assumption_scope_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "assumption");
  assumption_scope_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  assumption_scope_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", assumption_scope_node);

  xmlnodet assumption_result_function_node;
  assumption_result_function_node.add(
    "<xmlattr>.id", "assumption.resultfunction");
  assumption_result_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'),
    "assumption.resultfunction");
  assumption_result_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  assumption_result_function_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", assumption_result_function_node);

  xmlnodet enter_function_node;
  enter_function_node.add("<xmlattr>.id", "enterFunction");
  enter_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "enterFunction");
  enter_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  enter_function_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", enter_function_node);

  xmlnodet return_from_function_node;
  return_from_function_node.add("<xmlattr>.id", "returnFromFunction");
  return_from_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "returnFromFunction");
  return_from_function_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  return_from_function_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", return_from_function_node);

  xmlnodet end_line_node;
  end_line_node.add("<xmlattr>.id", "endline");
  end_line_node.put(xmlnodet::path_type("<xmlattr>|attr.name", '|'), "endline");
  end_line_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "int");
  end_line_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", end_line_node);

  xmlnodet end_offset_node;
  end_offset_node.add("<xmlattr>.id", "endoffset");
  end_offset_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "endoffset");
  end_offset_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "int");
  end_offset_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", end_offset_node);

  xmlnodet thread_id_node;
  thread_id_node.add("<xmlattr>.id", "threadId");
  thread_id_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "threadId");
  thread_id_node.put(xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  thread_id_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", thread_id_node);

  xmlnodet create_thread_node;
  create_thread_node.add("<xmlattr>.id", "createThread");
  create_thread_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "createThread");
  create_thread_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  create_thread_node.add("<xmlattr>.for", "edge");
  graphml.add_child("graphml.key", create_thread_node);

  xmlnodet witness_type_node;
  witness_type_node.add("<xmlattr>.id", "witness-type");
  witness_type_node.put(
    xmlnodet::path_type("<xmlattr>|attr.name", '|'), "witness-type");
  witness_type_node.put(
    xmlnodet::path_type("<xmlattr>|attr.type", '|'), "string");
  witness_type_node.add("<xmlattr>.for", "graph");
  graphml.add_child("graphml.key", witness_type_node);
}

static std::string iso8601_local_time()
{
  std::time_t t = std::time(nullptr);
  std::tm local_tm = *std::localtime(&t);

  char creation_time[64];
  std::strftime(
    creation_time, sizeof(creation_time), "%Y-%m-%dT%H:%M:%S%z", &local_tm);
  std::string timestr(creation_time);

  if (timestr.size() >= 5)
    timestr.insert(timestr.size() - 2, ":");
  return timestr;
}

bool is_invalid_memory_access(const std::string &comment)
{
  // The memcpy, memchr and memset checks start with a space.
  return has_prefix(comment, " dereference failure") ||
         (has_prefix(comment, "dereference failure") &&
          !has_prefix(comment, "dereference failure: forgotten memory")) ||
         has_prefix(comment, "array bounds violated") ||
         comment == "Operand of free must have zero pointer offset";
}

/// The property a witness is for: the one the violated claim belongs to when
/// that is an invalid dereference or free, else the one the options select.
static std::string witness_specification(
  const optionst &options,
  bool invalid_memory_access,
  const std::string &error_call)
{
  const std::string memsafety = "G valid-free|valid-deref|valid-memtrack";
  if (invalid_memory_access)
    return memsafety;
  // SV-COMP's `G ! overflow` is signed integer overflow only, so the flags
  // that check unsigned wraparound or floating-point overflow do not claim it.
  if (
    options.get_bool_option("overflow-check") ||
    options.get_bool_option("signed-underflow-check"))
    return "G ! overflow";
  if (options.get_bool_option("memory-leak-check"))
    return options.get_bool_option("no-reachable-memory-leak")
             ? memsafety
             : "G valid-memcleanup";
  if (options.get_bool_option("data-races-check"))
    return "G ! data-race";
  if (options.get_bool_option("termination"))
    return "F end";
  return "G ! call(" + error_call + ")";
}

void _create_graph_node(
  std::string &verifiedfile,
  optionst &options,
  xmlnodet &graphnode,
  bool invalid_memory_access = false)
{
  graphnode.add("<xmlattr>.edgedefault", "directed");

  xmlnodet pProducer;
  pProducer.add("<xmlattr>.key", "producer");

  std::string producer = options.get_option("witness-producer");
  if (producer.empty())
  {
    producer = "ESBMC " + std::string(ESBMC_VERSION);
    if (options.get_bool_option("k-induction"))
      producer += " kind";
    else if (options.get_bool_option("k-induction-parallel"))
      producer += " kind";
    else if (options.get_bool_option("falsification"))
      producer += " falsi";
    else if (options.get_bool_option("incremental-bmc"))
      producer += " incr";
  }

  pProducer.put_value(producer);

  graphnode.add_child("data", pProducer);

  xmlnodet pSourceCodeLang;
  pSourceCodeLang.add("<xmlattr>.key", "sourcecodelang");
  pSourceCodeLang.put_value("C");
  graphnode.add_child("data", pSourceCodeLang);

  xmlnodet pArchitecture;
  pArchitecture.add("<xmlattr>.key", "architecture");
  pArchitecture.put_value(std::to_string(config.ansi_c.word_size) + "bit");
  graphnode.add_child("data", pArchitecture);

  xmlnodet pProgramFile;
  pProgramFile.add("<xmlattr>.key", "programfile");
  std::string program_file = options.get_option("witness-programfile");
  if (program_file.empty())
    pProgramFile.put_value(verifiedfile);
  else
    pProgramFile.put_value(program_file);
  graphnode.add_child("data", pProgramFile);

  std::string programFileHash;
  if (program_file.empty())
    generate_sha256_hash_for_file(verifiedfile.c_str(), programFileHash);
  else
    generate_sha256_hash_for_file(program_file.c_str(), programFileHash);
  xmlnodet pProgramHash;
  pProgramHash.add("<xmlattr>.key", "programhash");
  pProgramHash.put_value(programFileHash);
  graphnode.add_child("data", pProgramHash);

  xmlnodet pDataSpecification;
  pDataSpecification.add("<xmlattr>.key", "specification");
  pDataSpecification.put_value(
    "CHECK( init(main()), LTL(" +
    witness_specification(
      options, invalid_memory_access, "__VERIFIER_error()") +
    ") )");
  graphnode.add_child("data", pDataSpecification);

  xmlnodet p_creationTime;
  p_creationTime.add("<xmlattr>.key", "creationtime");

  p_creationTime.put_value(iso8601_local_time());
  graphnode.add_child("data", p_creationTime);
}

void _create_yaml_metadata_emitter(
  const std::string &verifiedfile,
  const optionst &options,
  YAML::Emitter &metadata,
  const std::string &format_version = "2.1",
  bool invalid_memory_access = false)
{
  metadata << YAML::BeginMap;
  metadata << YAML::Key << "format_version" << YAML::Value << YAML::DoubleQuoted
           << format_version;

  std::string uuid =
    boost::uuids::to_string(boost::uuids::random_generator()());
  metadata << YAML::Key << "uuid" << YAML::Value << YAML::DoubleQuoted << uuid;

  // Creation_time ISO 8601
  metadata << YAML::Key << "creation_time" << YAML::Value << YAML::DoubleQuoted
           << iso8601_local_time();

  metadata << YAML::Key << "producer" << YAML::BeginMap;
  std::string producer_str = options.get_option("witness-producer");
  if (producer_str.empty())
  {
    producer_str = "ESBMC";
    if (
      options.get_bool_option("k-induction") ||
      options.get_bool_option("k-induction-parallel"))
      producer_str += " kind";
    else if (options.get_bool_option("falsification"))
      producer_str += " falsi";
    else if (options.get_bool_option("incremental-bmc"))
      producer_str += " incr";
  }
  metadata << YAML::Key << "name" << YAML::Value << YAML::DoubleQuoted
           << producer_str;
  metadata << YAML::Key << "version" << YAML::Value << YAML::DoubleQuoted
           << ESBMC_VERSION;
  metadata << YAML::EndMap;

  metadata << YAML::Key << "task" << YAML::BeginMap;

  /* Every positional argument: a waypoint may name any of them, and
     README-YAML.md requires a waypoint's file_name to be in this list. */
  std::vector<std::string> input_files = config.args;
  if (input_files.empty())
    input_files.push_back(verifiedfile);

  metadata << YAML::Key << "input_files" << YAML::BeginSeq;
  for (const std::string &input_file : input_files)
    metadata << YAML::DoubleQuoted << input_file;
  metadata << YAML::EndSeq;

  metadata << YAML::Key << "input_file_hashes" << YAML::BeginMap;
  for (const std::string &input_file : input_files)
  {
    std::string file_hash;
    generate_sha256_hash_for_file(input_file.c_str(), file_hash);
    metadata << YAML::Key << YAML::DoubleQuoted << input_file << YAML::Value
             << YAML::DoubleQuoted << file_hash;
  }
  metadata << YAML::EndMap;

  metadata << YAML::Key << "specification" << YAML::Value << YAML::DoubleQuoted
           << witness_specification(
                options, invalid_memory_access, "reach_error()");

  metadata << YAML::Key << "data_model" << YAML::Value << YAML::DoubleQuoted
           << (config.ansi_c.word_size == 32 ? "ILP32" : "LP64");
  metadata << YAML::Key << "language" << YAML::Value << YAML::DoubleQuoted
           << "C";

  metadata << YAML::EndMap;
  metadata << YAML::EndMap;
}

void create_violation_graph_node(
  std::string &verifiedfile,
  optionst &options,
  xmlnodet &graphnode,
  bool invalid_memory_access)
{
  _create_graph_node(verifiedfile, options, graphnode, invalid_memory_access);
  xmlnodet pWitnessType;
  pWitnessType.add("<xmlattr>.key", "witness-type");
  pWitnessType.put_value("violation_witness");
  graphnode.add_child("data", pWitnessType);
}

void create_correctness_graph_node(
  std::string &verifiedfile,
  optionst &options,
  xmlnodet &graphnode)
{
  _create_graph_node(verifiedfile, options, graphnode);
  xmlnodet pWitnessType;
  pWitnessType.add("<xmlattr>.key", "witness-type");
  pWitnessType.put_value("correctness_witness");
  graphnode.add_child("data", pWitnessType);
}

void create_correctness_yaml_emitter(
  std::string &verifiedfile,
  optionst &options,
  YAML::Emitter &root)
{
  root << YAML::BeginSeq;
  root << YAML::BeginMap;
  root << YAML::Key << "entry_type" << YAML::Value << YAML::DoubleQuoted
       << "invariant_set";

  root << YAML::Key << "metadata";
  _create_yaml_metadata_emitter(verifiedfile, options, root);
}

void create_violation_yaml_emitter(
  std::string &verifiedfile,
  optionst &options,
  YAML::Emitter &root,
  const std::string &format_version,
  bool invalid_memory_access)
{
  root << YAML::BeginSeq;
  root << YAML::BeginMap;
  root << YAML::Key << "entry_type" << YAML::Value << YAML::DoubleQuoted
       << "violation_sequence";

  root << YAML::Key << "metadata";
  _create_yaml_metadata_emitter(
    verifiedfile, options, root, format_version, invalid_memory_access);
}

void check_replace_invalid_assignment(std::string &assignment)
{
  std::smatch m;
  /* looking for undesired in the assignment */
  if (
    std::regex_search(assignment, m, std::regex("&dynamic_([0-9]+)_value")) ||
    std::regex_search(assignment, m, std::regex("dynamic_([0-9]+)_array")) ||
    std::regex_search(assignment, m, std::regex("anonymous at")) ||
    std::regex_search(assignment, m, std::regex("Union")) ||
    std::regex_search(assignment, m, std::regex("&")) ||
    std::regex_search(assignment, m, std::regex("@")) ||
    std::regex_search(assignment, m, std::regex("POINTER_OFFSET")) ||
    std::regex_search(assignment, m, std::regex("SAME-OBJECT")) ||
    std::regex_search(assignment, m, std::regex("CONCAT")) ||
    std::regex_search(assignment, m, std::regex("BITCAST:")) ||
    std::regex_search(assignment, m, std::regex("byte_extract")) ||
    std::regex_search(assignment, m, std::regex("byte_update")) ||
    /* Aggregate initialisers ({ ... }, including nested and array-of forms)
     * are not valid C scalar expressions, so the SV-COMP witness validators
     * (CPAchecker, cpa-witness2test) reject the whole automaton when one
     * appears in an assumption. Dropping the assumption only loses replay
     * precision; it never changes the verdict. See #1520 (nested array). */
    std::regex_search(assignment, m, std::regex("[{}]")))
    assignment.clear();
}

std::string
get_formated_assignment(const namespacet &ns, const goto_trace_stept &step)
{
  std::string assignment = "";
  if (
    !is_nil_expr(step.value) && is_constant_expr(step.value) &&
    !is_constant_array2t(step.value) && !is_constant_array_of2t(step.value) &&
    !is_constant_struct2t(step.value) && !is_constant_union2t(step.value) &&
    is_valid_witness_step(ns, step))
  {
    assignment += from_expr(ns, "", step.lhs, presentationt::WITNESS);
    assignment += " == ";
    assignment += from_expr(ns, "", step.value, presentationt::WITNESS);
    assignment += ';';

    std::replace(assignment.begin(), assignment.end(), '$', '_');
    check_replace_invalid_assignment(assignment);
  }
  return assignment;
}

bool is_valid_witness_step(const namespacet &ns, const goto_trace_stept &step)
{
  languagest languages(ns, configured_language());
  std::string lhsexpr;
  languages.from_expr(
    migrate_expr_back(step.lhs), lhsexpr, presentationt::WITNESS);
  std::string location = step.pc->location.to_string();
  return (
    (location.find("built-in") & location.find("library") &
     lhsexpr.find("__ESBMC") & lhsexpr.find("stdin") & lhsexpr.find("stdout") &
     lhsexpr.find("stderr") & lhsexpr.find("sys_")) == std::string::npos);
}

BigInt get_line_number(
  const std::string &verified_file,
  BigInt relative_line_number,
  optionst &options)
{
  std::string program_file = options.get_option("witness-programfile");
  /* check if it is necessary to get the relative line */
  if (program_file.empty() || verified_file == program_file)
  {
    return relative_line_number;
  }
  std::string line;
  std::string relative_content;
  std::ifstream stream_relative(verified_file);
  std::ifstream stream_programfile(program_file);
  BigInt line_count = 0;

  /* get the relative content */
  if (stream_relative.is_open())
  {
    while (getline(stream_relative, line) && line_count < relative_line_number)
    {
      relative_content = line;
      ++line_count;
    }
  }
  /* file for the line in the programfile */
  line_count = 1;
  if (stream_programfile.is_open())
  {
    while (getline(stream_programfile, line) && line != relative_content)
    {
      ++line_count;
    }
  }
  return line_count;
}

/* The source lines of @p call's file, with @p line and @p column set to where
   @p call starts in them, 0-based; null when there is no such position. */
static const std::vector<std::string> *
source_at(const locationt &call, size_t &line, size_t &column)
{
  // One cached copy per source file, never freed; witnesses read few files.
  static std::unordered_map<std::string, std::vector<std::string>> files;
  const std::string file = call.get_file().as_string();
  line = std::atoi(call.get_line().c_str());
  column = std::atoi(call.get_column().c_str());
  if (file.empty() || line == 0 || column == 0)
    return nullptr;
  auto [it, fresh] = files.try_emplace(file);
  if (fresh)
  {
    std::ifstream in(file);
    for (std::string text; std::getline(in, text);)
      it->second.push_back(text);
  }
  const std::vector<std::string> &lines = it->second;
  if (line > lines.size() || column > lines[line - 1].size())
    return nullptr;
  --line;
  --column;
  return &lines;
}

static locationt moved_to(const locationt &call, size_t line, size_t column)
{
  locationt l = call;
  l.set_line(line + 1);
  l.set_column(column + 1);
  return l;
}

std::optional<locationt> nondet_call_rparen(const locationt &call)
{
  size_t line;
  size_t column;
  const std::vector<std::string> *lines = source_at(call, line, column);
  if (lines == nullptr)
    return std::nullopt;

  static const std::regex head(R"(^\w*nondet\w*\s*\()");
  std::smatch m;
  const std::string rest = (*lines)[line].substr(column);
  if (!std::regex_search(rest, m, head))
    return std::nullopt;

  // The calls take no arguments: the ')' is the next non-blank character.
  size_t c = column + m.length(0);
  for (size_t l = line; l < lines->size(); ++l, c = 0)
  {
    const size_t p = (*lines)[l].find_first_not_of(" \t", c);
    if (p == std::string::npos)
      continue;
    if ((*lines)[l][p] != ')')
      return std::nullopt;
    return moved_to(call, l, p);
  }
  return std::nullopt;
}

/* The line and column of the ')' that closes a '(' just before @p column on
   @p line, skipping literals. A comment could hold either, so give up on one.
 */
static std::optional<std::pair<size_t, size_t>>
closing_paren(const std::vector<std::string> &lines, size_t line, size_t column)
{
  size_t depth = 1;
  char quote = 0;
  for (size_t l = line, c = column; l < lines.size(); ++l, c = 0)
    for (; c < lines[l].size(); ++c)
    {
      const char ch = lines[l][c];
      const char next = c + 1 < lines[l].size() ? lines[l][c + 1] : 0;
      if (quote)
      {
        c += ch == '\\';
        quote = ch == quote ? 0 : quote;
      }
      else if (ch == '"' || ch == '\'')
        quote = ch;
      else if (ch == '/' && (next == '/' || next == '*'))
        return std::nullopt;
      else if (ch == '(')
        ++depth;
      else if (ch == ')' && --depth == 0)
        return std::make_pair(l, c);
    }
  return std::nullopt;
}

std::optional<locationt> call_rparen(const locationt &call)
{
  size_t line;
  size_t column;
  const std::vector<std::string> *lines = source_at(call, line, column);
  if (lines == nullptr)
    return std::nullopt;

  static const std::regex head(R"(^(?:\(\s*void\s*\)\s*)?\w+\s*\()");
  std::smatch m;
  const std::string rest = (*lines)[line].substr(column);
  if (!std::regex_search(rest, m, head))
    return std::nullopt;

  const auto rparen = closing_paren(*lines, line, column + m.length(0));
  if (!rparen)
    return std::nullopt;
  return moved_to(call, rparen->first, rparen->second);
}

std::string read_line(std::string file, BigInt line_number)
{
  std::string line;
  std::string line_code = "";
  std::ifstream stream(file);
  BigInt line_count = 0;
  if (stream.is_open())
  {
    while (getline(stream, line) && line_count < line_number)
    {
      line_code = line;
      ++line_count;
    }
  }
  return line_code;
}

locationt full_expression_start(const locationt &loc)
{
  const size_t line = std::atoi(loc.get_line().c_str());
  const size_t column = std::atoi(loc.get_column().c_str());
  if (line == 0 || column == 0)
    return loc;

  /* Only a start on the same line is taken: CPAchecker resolves a target
     through a statement starting on its line and fails without one, so a
     condition on a later line, e.g. a do-while's, keeps its statement. */
  const std::string src = read_line(loc.get_file().as_string(), line);
  const size_t i = column - 1;
  if (i >= src.size())
    return loc;

  const auto skip_ws = [&](size_t p) {
    return p >= src.size() ? std::string::npos
                           : src.find_first_not_of(" \t\r", p);
  };
  const auto is_ident = [&](size_t p) {
    return p < src.size() &&
           (std::isalnum(static_cast<unsigned char>(src[p])) || src[p] == '_');
  };
  // The first of @p stops at bracket depth 0 from @p p on.
  const auto find_top = [&](size_t p, const char *stops) {
    for (int depth = 0; p < src.size(); ++p)
    {
      if (depth == 0 && std::strchr(stops, src[p]))
        return p;
      if (std::strchr("([{", src[p]))
        ++depth;
      else if (std::strchr(")]}", src[p]) && --depth < 0)
        break;
    }
    return std::string::npos;
  };
  const auto after_lparen = [&](size_t p) {
    p = skip_ws(p);
    return p != std::string::npos && src[p] == '(' ? skip_ws(p + 1)
                                                   : std::string::npos;
  };

  size_t end = i;
  while (is_ident(end))
    ++end;
  const std::string word = src.substr(i, end - i);

  size_t p = std::string::npos;
  if (word == "if" || word == "while" || word == "switch")
    p = after_lparen(end);
  else if (word == "for")
  {
    // A check at `for` belongs to the condition: the clauses around it carry
    // their own locations.
    p = find_top(after_lparen(end), ";");
    p = p == std::string::npos ? p : skip_ws(p + 1);
  }
  else if (word == "return")
    p = skip_ws(end);
  else if (!word.empty())
  {
    // Two adjacent identifiers start a declaration (`T x = e;`, `T *x = e;`);
    // its full expression is the initialiser. With several declarators the
    // check's own one is unknown, so those keep the declaration.
    size_t q = src.find_first_not_of(" \t*", end);
    if (
      q != end && is_ident(q) &&
      !std::isdigit(static_cast<unsigned char>(src[q])))
    {
      const size_t eq = find_top(q, "=,;");
      const size_t semi = eq == std::string::npos ? eq : find_top(eq + 1, ",;");
      // `x * y == z;` is an expression statement.
      if (
        semi != std::string::npos && src[eq] == '=' && src[semi] == ';' &&
        src[eq + 1] != '=' && !std::strchr("!<>", src[eq - 1]))
        p = skip_ws(eq + 1);
    }
  }

  if (p == std::string::npos || std::strchr(";)", src[p]))
    return loc;

  locationt start = loc;
  start.set_column(p + 1);
  return start;
}

static const std::regex regex_invariants(
  "( "
  "+)?(__((VERIFIER|ESBMC))_)?(assume|assert)\\([a-zA-Z(-?(0-9))\\[\\]_>=+/"
  "*<~.&! \\(\\)]+\\);( +)?");

std::string
get_invariant(std::string verified_file, BigInt line_number, optionst &options)
{
  std::string invariant = "";
  std::string line_code = "";

  std::string program_file = options.get_option("witness-programfile");
  if (program_file.empty() || verified_file == program_file)
  {
    line_code = read_line(verified_file, line_number);
  }
  else
  {
    BigInt program_file_line_number =
      get_line_number(verified_file, line_number, options);
    line_code = read_line(program_file, program_file_line_number);
  }
  if (std::regex_match(line_code, regex_invariants))
  {
    std::regex re(R"((\([a-zA-Z(-?(0-9))\[\]_>=+/*<~.&! \(\)]+\)))");
    using reg_itr = std::regex_token_iterator<std::string::iterator>;
    for (reg_itr it{line_code.begin(), line_code.end(), re, 1}, end{};
         it != end;)
    {
      invariant = *it++;
      break;
    }
  }
  return invariant;
}

void generate_testcase_metadata()
{
  xmlnodet metadata;

  metadata.put("test-metadata.sourcecodelang", "C");

  std::string producer = config.options.get_option("witness-producer");
  if (producer.empty())
  {
    producer = "ESBMC " + std::string(ESBMC_VERSION);
    if (config.options.get_bool_option("k-induction"))
      producer += " kind";
    else if (config.options.get_bool_option("k-induction-parallel"))
      producer += " kind";
    else if (config.options.get_bool_option("falsification"))
      producer += " falsi";
    else if (config.options.get_bool_option("incremental-bmc"))
      producer += " incr";
  }

  metadata.put("test-metadata.producer", producer);
  metadata.put(
    "test-metadata.specification",
    "CHECK( LTL(G ! call(__VERIFIER_error())) )");
  metadata.put(
    "test-metadata.programfile", config.options.get_option("input-file"));
  std::string programFileHash;
  generate_sha256_hash_for_file(
    config.options.get_option("input-file").c_str(), programFileHash);
  metadata.put("test-metadata.programhash", programFileHash);
  metadata.put("test-metadata.entryfunction", "main");
  metadata.put(
    "test-metadata.architecture",
    std::to_string(config.ansi_c.word_size) + "bit");

  // Conversion to string using the ISO 8601.
  // Source:
  // https://www.boost.org/doc/libs/1_49_0/doc/html/date_time/posix_time.html
  boost::posix_time::ptime creation_time =
    boost::posix_time::microsec_clock::universal_time();

  std::string tmp = boost::posix_time::to_iso_extended_string(creation_time);
  std::string new_creation_time = tmp.substr(0, tmp.find('.', 0));
  metadata.put("test-metadata.creationtime", new_creation_time);

  std::ofstream file("metadata.xml");
  boost::property_tree::write_xml(file, metadata);
}

static bool is_nondet_symbol_name(const std::string &name)
{
  // Only match return-value temporaries of explicit nondet function calls
  // (e.g. __VERIFIER_nondet_int()), named "...return_value$..._nondet_...".
  // Internal sideeffect::nondet assignments (e.g. from fscanf) are excluded:
  // those model I/O, not formal nondeterminism, and must not appear as
  // assumption waypoints in the witness.
  return name.contains("return_value$") && name.contains("nondet");
}

bool find_nondet_in_expr(const expr2tc &expr)
{
  // Returns true if any sub-expression of expr is a nondet symbol.
  // Recurses through all operands via get_sub_expr so compound expressions
  // (arithmetic, bitwise, casts, etc.) are handled without enumerating
  // expr_ids. Unlike get_nondet_symbol, non-nondet symbols do not cause early
  // return.
  if (!expr)
    return false;

  if (is_symbol2t(expr))
    return is_nondet_symbol_name(to_symbol2t(expr).thename.as_string());

  size_t n = expr->get_num_sub_exprs();
  for (size_t i = 0; i < n; ++i)
  {
    const expr2tc *sub = expr->get_sub_expr(i);
    if (sub && find_nondet_in_expr(*sub))
      return true;
  }

  return false;
}

#include <util/lang/c_types.h>
#include <util/expr/type_byte_size.h>
#include <algorithm>
#include <climits>
#include <set>
#include <unordered_set>
#include <boost/property_tree/detail/xml_parser_writer_settings.hpp>
#include <cassert>
#include <goto-symex/equation/slice.h>
#include <irep2/irep2_utils.h>

static expr2tc zero_fill_aggregate(
  const type2tc &expected_type,
  const expr2tc &value,
  const expr2tc &root_expr,
  const symex_target_equationt &target,
  smt_convt &smt_conv);

/// row_stride if it is a constant, 0 otherwise.
static uint64_t constant_stride(const type2tc &row)
{
  const expr2tc stride = row_stride(row);
  return is_constant_int2t(stride) &&
             to_constant_int2t(stride).value.is_uint64()
           ? to_constant_int2t(stride).value.to_uint64()
           : 0;
}

/// Whether the solver can read one element of the array `root`: it has no term
/// for a struct in an array, whose value smt_convt::get would rebuild in full
/// for each element.
static bool can_read_element(expr2tc root)
{
  bool in_member = false;
  for (;;)
  {
    if (is_member2t(root))
    {
      in_member = true;
      root = to_member2t(root).source_value;
    }
    else if (is_index2t(root) && !in_member)
      root = to_index2t(root).source_value;
    else
      return is_symbol2t(root);
  }
}

/// The model's values for the elements of the array `root_expr`, whose `value`
/// is a flat row of padded rows, cut short if it is large (#11249). An element
/// `value` lacks is read on its own; a row it lacks is nil.
static std::vector<expr2tc> read_flattened_elements(
  const array_type2t &at,
  const expr2tc &value,
  const expr2tc &root_expr,
  uint64_t stride,
  smt_convt &smt_conv)
{
  std::vector<expr2tc> flat;
  if (value && is_constant_array2t(value))
    flat = to_constant_array2t(value).datatype_members;
  std::vector<expr2tc> elems(
    to_constant_int2t(at.array_size).value.to_uint64());
  const size_t present = std::min<uint64_t>(elems.size(), flat.size() / stride);
  const bool readable = can_read_element(root_expr);
  if (present < elems.size() && !readable && !is_index2t(root_expr))
    log_warning(
      "the model value of {} is incomplete: the rest is shown as zero, and "
      "witnesses that differ only there may repeat",
      from_expr(root_expr));
  // zero_fill_aggregate gives a row, as long as its stride here, its own size.
  for (size_t i = 0; i < present; ++i)
    elems[i] =
      is_array_type(at.subtype)
        ? constant_array2tc(
            at.subtype,
            std::vector<expr2tc>(
              flat.begin() + i * stride, flat.begin() + (i + 1) * stride))
        : flat[i];
  if (!is_array_type(at.subtype) && readable)
    for (size_t i = present; i < elems.size(); ++i)
      elems[i] = smt_conv.get(
        index2tc(at.subtype, root_expr, constant_int2tc(index_type2(), i)));
  return elems;
}

static constexpr int max_witness_elements = 1 << 17;

/// Whether a witness holds only the elements the trace reads of an array: it
/// has too many to read them all from the model, let alone to print or block
/// them (each costs several KB), or smt_convt::get cannot tell how many.
static bool is_read_sparsely(const type2tc &type)
{
  if (!is_array_type(type))
    return false;
  for (type2tc t = type; is_array_type(t); t = to_array_type(t).subtype)
  {
    if (to_array_type(t).size_is_infinite)
      return false;
    if (!is_constant_int2t(to_array_type(t).array_size))
      return true;
  }
  return to_constant_int2t(to_array_type(type).array_size).value >
         max_witness_elements;
}

/// Whether two types are the same, taking a size that is not a constant to
/// match any: a VLA's row can spell its size in more than one way.
static bool may_be_same_type(const type2tc &a, const type2tc &b)
{
  if (a == b || !is_array_type(a) || !is_array_type(b))
    return a == b;
  const array_type2t &x = to_array_type(a);
  const array_type2t &y = to_array_type(b);
  if (x.size_is_infinite || y.size_is_infinite)
    return false;
  return (!is_constant_int2t(x.array_size) ||
          !is_constant_int2t(y.array_size) || x.array_size == y.array_size) &&
         may_be_same_type(x.subtype, y.subtype);
}

/// Whether `expr` reads an array of type `array_type`.
static bool reads_array(
  const expr2tc &expr,
  const type2tc &array_type,
  std::unordered_set<expr2tc, irep2_hash> &visited)
{
  if (!expr || !visited.insert(expr).second)
    return false;
  bool found =
    is_index2t(expr) &&
    may_be_same_type(to_index2t(expr).source_value->type, array_type);
  expr->foreach_operand([&](const expr2tc &e) {
    found = found || reads_array(e, array_type, visited);
  });
  return found;
}

/// Adds to `reads` the model's value of each index at which `expr` reads an
/// array of type `array_type`. False if one has no single value: the model
/// gives none, or it is under a quantifier.
static bool collect_read_indices(
  const expr2tc &expr,
  const type2tc &array_type,
  smt_convt &smt_conv,
  std::unordered_set<expr2tc, irep2_hash> &visited,
  std::set<BigInt> &reads)
{
  if (!expr || !visited.insert(expr).second)
    return true;
  if (is_forall2t(expr) || is_exists2t(expr))
  {
    std::unordered_set<expr2tc, irep2_hash> quantified;
    return !reads_array(expr, array_type, quantified);
  }
  bool complete = true;
  if (
    is_index2t(expr) &&
    may_be_same_type(to_index2t(expr).source_value->type, array_type))
  {
    const expr2tc index = smt_conv.get(to_index2t(expr).index);
    if (index && is_constant_int2t(index))
      reads.insert(to_constant_int2t(index).value);
    else
      complete = false;
  }
  expr->foreach_operand([&](const expr2tc &e) {
    complete &= collect_read_indices(e, array_type, smt_conv, visited, reads);
  });
  return complete;
}

/// The value of an array read sparsely: zero, updated with the elements the
/// trace reads. The program runs the same way whatever the others hold.
static expr2tc read_sparse_array(
  const type2tc &type,
  const expr2tc &root_expr,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  const array_type2t &at = to_array_type(type);
  std::set<BigInt> reads;
  std::unordered_set<expr2tc, irep2_hash> visited;
  bool complete = true;
  for (const auto &step : target.SSA_steps)
  {
    if (step.ignore || !smt_conv.l_get(step.guard).is_true())
      continue;
    complete &= collect_read_indices(
      step.is_assignment() ? step.rhs : step.cond,
      type,
      smt_conv,
      visited,
      reads);
  }

  const expr2tc size = smt_conv.get(at.array_size);
  if (!complete)
  {
    if (
      size && is_constant_int2t(size) &&
      to_constant_int2t(size).value <= max_witness_elements)
      for (BigInt i = 0; i < to_constant_int2t(size).value; ++i)
        reads.insert(i);
    else
      log_warning(
        "cannot tell which elements of {} the program reads: the witnesses may "
        "lack some, and more may exist",
        from_expr(root_expr));
  }
  expr2tc value = gen_zero(type, true);
  for (const BigInt &i : reads)
  {
    if (
      i.is_negative() ||
      (size && is_constant_int2t(size) && i >= to_constant_int2t(size).value))
      continue;
    const expr2tc index = constant_int2tc(index_type2(), i);
    const expr2tc elem = index2tc(at.subtype, root_expr, index);
    value = with2tc(
      type,
      value,
      index,
      zero_fill_aggregate(
        at.subtype, smt_conv.get(elem), elem, target, smt_conv));
  }
  return value;
}

/// zero_fill_aggregate for an array; nil if the solver gives no value for it.
static expr2tc zero_fill_array(
  const type2tc &expected_type,
  const expr2tc &value,
  const expr2tc &root_expr,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  if (is_read_sparsely(expected_type))
    return read_sparse_array(expected_type, root_expr, target, smt_conv);

  const array_type2t &at = to_array_type(expected_type);
  std::vector<expr2tc> elems;
  // An array that is an element of another is a row of a flattened array.
  const bool flattened = (is_array_type(at.subtype) || is_index2t(root_expr)) &&
                         !at.size_is_infinite &&
                         is_constant_int2t(at.array_size);
  const uint64_t stride = flattened ? constant_stride(at.subtype) : 0;
  if (stride)
    elems = read_flattened_elements(at, value, root_expr, stride, smt_conv);
  else
  {
    expr2tc effective = value;
    if (!effective || !is_constant_array2t(effective))
      effective = smt_conv.get_by_ast(root_expr);
    if (!effective || !is_constant_array2t(effective))
      return expr2tc();
    elems = to_constant_array2t(effective).datatype_members;
    // smt_convt::get_array cuts a large array short.
    if (
      is_constant_int2t(at.array_size) &&
      to_constant_int2t(at.array_size).value > elems.size())
      elems = read_flattened_elements(at, effective, root_expr, 1, smt_conv);
  }

  for (size_t i = 0; i < elems.size(); ++i)
  {
    expr2tc idx_root =
      index2tc(at.subtype, root_expr, constant_int2tc(index_type2(), i));
    elems[i] =
      zero_fill_aggregate(at.subtype, elems[i], idx_root, target, smt_conv);
  }
  return constant_array2tc(expected_type, elems);
}

// Replace nil and missing aggregate components with zero (and
// re-query the solver for partially-resolved aggregates) so every
// witness renders a complete initialiser. SMT models leave
// unconstrained fields/elements unspecified; per the SMT-LIB
// default-model convention we surface them as zero rather than
// silently dropping them. Walks the *type* (not the value) so missing
// trailing members of a constant_struct2t are filled, and recurses
// into nested structs, unions and arrays.
//
// The expected type comes from the nondet symbol; `value` is what
// smt_convt::get() returned for `root_expr` and may be nil at any
// level. Some backends (notably Z3) return outer aggregates whose
// nested struct/array fields are not expanded — e.g. `{ .c=N,
// .i=member(sym).i }` for a struct whose `.i` member is itself a
// struct, because smt_convt::get's member-id case skips the tuple
// re-query when the result is struct-typed. When `value` isn't the
// matching constant_* for an aggregate type, we re-resolve it via
// get_by_ast on the root expression — that AST-based path goes through
// the tuple_get / get_array machinery which recurses through nested
// tuple-selects and produces fully materialised leaves, and (unlike
// get_by_type) accepts a non-symbol root such as a member access. This keeps
// the multi-witness blocking clause sound: make_blocking_expr builds
// equalities against value_expr, so any unresolved subterm there
// would block nothing.
static expr2tc zero_fill_aggregate(
  const type2tc &expected_type,
  const expr2tc &value,
  const expr2tc &root_expr,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  if (is_struct_type(expected_type))
  {
    const struct_type2t &st = to_struct_type(expected_type);
    expr2tc effective = value;
    if (!effective || !is_constant_struct2t(effective))
      effective = smt_conv.get_by_ast(root_expr);
    const constant_struct2t *cs = (effective && is_constant_struct2t(effective))
                                    ? &to_constant_struct2t(effective)
                                    : nullptr;
    std::vector<expr2tc> members;
    members.reserve(st.members.size());
    for (size_t i = 0; i < st.members.size(); ++i)
    {
      expr2tc field_root =
        member2tc(st.members[i], root_expr, st.member_names[i]);
      expr2tc field_val = (cs && i < cs->datatype_members.size())
                            ? cs->datatype_members[i]
                            : expr2tc();
      members.push_back(zero_fill_aggregate(
        st.members[i], field_val, field_root, target, smt_conv));
    }
    return constant_struct2tc(expected_type, members);
  }

  if (is_union_type(expected_type) && value && is_constant_union2t(value))
  {
    const union_type2t &ut = to_union_type(expected_type);
    const constant_union2t &cu = to_constant_union2t(value);
    if (cu.datatype_members.size() == 1 && !ut.member_names.empty())
    {
      // Resolve the active member's declared type. init_field must
      // name a declared member; a mismatch is an upstream invariant
      // violation and we refuse to silently emit a malformed witness.
      size_t idx = ut.member_names.size();
      for (size_t i = 0; i < ut.member_names.size(); ++i)
        if (ut.member_names[i] == cu.init_field)
        {
          idx = i;
          break;
        }
      assert(
        idx < ut.member_names.size() &&
        "constant_union2t::init_field not in union_type2t::member_names");
      expr2tc field_root = member2tc(ut.members[idx], root_expr, cu.init_field);
      std::vector<expr2tc> ops = {zero_fill_aggregate(
        ut.members[idx], cu.datatype_members[0], field_root, target, smt_conv)};
      return constant_union2tc(expected_type, cu.init_field, ops);
    }
  }

  if (is_array_type(expected_type))
  {
    expr2tc filled =
      zero_fill_array(expected_type, value, root_expr, target, smt_conv);
    if (filled)
      return filled;
  }

  // Primitive (or unhandled aggregate) leaf. A nil or non-constant value
  // means the solver didn't materialise it — fall back to zero.
  if (!value || !is_constant_expr(value))
    return gen_zero(expected_type);

  return value;
}

// Whether little_endian_bits lays out an object of `type` the way a C compiler
// does: no complex or vector types, no long double (x87 extended, not the
// IEEE format ESBMC models), and no nested arrays, whose model values may be
// incomplete (read_flattened_elements).
static bool has_known_byte_layout(const type2tc &type)
{
  auto all_known = [](const std::vector<type2tc> &members) {
    return std::all_of(members.begin(), members.end(), has_known_byte_layout);
  };

  switch (type->type_id)
  {
  case type2t::bool_id:
  case type2t::signedbv_id:
  case type2t::unsignedbv_id:
  case type2t::pointer_id:
    return true;
  case type2t::floatbv_id:
  {
    const unsigned width = type->get_width();
    return width == 16 || width == 32 || width == 64;
  }
  case type2t::struct_id:
    return all_known(to_struct_type(type).members);
  case type2t::union_id:
    return all_known(to_union_type(type).members);
  case type2t::array_id:
  {
    const type2tc &element = to_array_type(type).subtype;
    return !is_array_type(element) && has_known_byte_layout(element);
  }
  default:
    return false;
  }
}

static std::optional<BigInt> little_endian_array_bits(const expr2tc &value);

// The bits of constant `value` in memory order on a little-endian target,
// lowest address first; nullopt for a shape it cannot lay out. A pointer is
// laid out as null: a test harness cannot reproduce an address.
static std::optional<BigInt> little_endian_bits(const expr2tc &value)
{
  // The model may leave a member without a value, e.g. a pointer under
  // Bitwuzla.
  if (!value)
    return std::nullopt;

  if (is_pointer_type(value))
    return BigInt(0);

  if (is_constant_int2t(value))
  {
    BigInt bits = to_constant_int2t(value).value;
    if (bits.is_negative())
      bits += BigInt::power2(value->type->get_width());
    return bits;
  }

  if (is_constant_bool2t(value))
    return BigInt(to_constant_bool2t(value).value ? 1 : 0);

  if (is_constant_floatbv2t(value))
    return to_constant_floatbv2t(value).value.pack();

  if (is_bitcast2t(value))
    return little_endian_bits(to_bitcast2t(value).from);

  if (is_constant_struct2t(value))
  {
    const struct_type2t &type = to_struct_type(value->type);
    const auto &members = to_constant_struct2t(value).datatype_members;
    BigInt bits = 0;
    for (std::size_t i = 0; i < members.size(); ++i)
    {
      std::optional<BigInt> member = is_pointer_type(type.members[i])
                                       ? BigInt(0)
                                       : little_endian_bits(members[i]);
      if (!member)
        return std::nullopt;
      bits +=
        *member *
        BigInt::power2(
          member_offset_bits(value->type, type.member_names[i]).to_uint64());
    }
    return bits;
  }

  // The model gives every member, each a view of the same bits; the widest
  // one covers them all.
  if (is_constant_union2t(value))
  {
    const expr2tc *widest = nullptr;
    for (const expr2tc &member : to_constant_union2t(value).datatype_members)
      if (
        member && (!widest || type_byte_size_bits(member->type) >
                                type_byte_size_bits((*widest)->type)))
        widest = &member;
    return widest ? little_endian_bits(*widest) : std::nullopt;
  }

  if (is_array_type(value))
    return little_endian_array_bits(value);

  return std::nullopt;
}

// little_endian_bits for an array.
static std::optional<BigInt> little_endian_array_bits(const expr2tc &value)
{
  if (is_read_sparsely(value->type))
  {
    const uint64_t width =
      type_byte_size_bits(to_array_type(value->type).subtype).to_uint64();
    BigInt bits = 0;
    for (expr2tc v = value; is_with2t(v); v = to_with2t(v).source_value)
    {
      const with2t &with = to_with2t(v);
      const std::optional<BigInt> element =
        little_endian_bits(with.update_value);
      if (!element)
        return std::nullopt;
      bits += *element *
              BigInt::power2(
                to_constant_int2t(with.update_field).value.to_uint64() * width);
    }
    return bits;
  }

  if (is_constant_array2t(value))
  {
    const type2tc &element_type = to_array_type(value->type).subtype;
    const auto &elements = to_constant_array2t(value).datatype_members;
    const uint64_t width = type_byte_size_bits(element_type).to_uint64();
    BigInt bits = 0;
    for (std::size_t i = 0; i < elements.size(); ++i)
    {
      std::optional<BigInt> element = is_pointer_type(element_type)
                                        ? BigInt(0)
                                        : little_endian_bits(elements[i]);
      if (!element)
        return std::nullopt;
      bits += *element * BigInt::power2(i * width);
    }
    return bits;
  }

  return std::nullopt;
}

// testcov's harness implements __VERIFIER_nondet_memory as one
// __VERIFIER_nondet_uchar() per byte, while ESBMC's model may havoc the whole
// object in one step, so the object's model value is fed to it bytewise.
// Leaves `results` unchanged for an object it cannot lay out.
static void collect_nondet_bytes(
  const expr2tc &nondet,
  const symex_target_equationt &target,
  smt_convt &smt_conv,
  std::vector<collected_nondet_value> &results)
{
  if (
    config.ansi_c.endianess != configt::ansi_ct::IS_LITTLE_ENDIAN ||
    !has_known_byte_layout(nondet->type))
    return;

  BigInt size;
  try
  {
    size = type_byte_size(nondet->type);
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
    return;
  }

  std::optional<BigInt> bits = little_endian_bits(zero_fill_aggregate(
    nondet->type, smt_conv.get(nondet), nondet, target, smt_conv));
  if (!bits || !size.is_uint64())
    return;

  const std::string &name = to_symbol2t(nondet).thename.as_string();
  for (uint64_t i = 0; i < size.to_uint64(); ++i)
  {
    collected_nondet_value val;
    val.symbol_name = fmt::format("{}[{}]", name, i);
    val.symbol_expr =
      byte_extract2tc(get_uint8_type(), nondet, gen_ulong(i), false);
    val.value_expr = constant_int2tc(get_uint8_type(), *bits % 256);
    val.type = val.value_expr->type;
    results.push_back(val);
    *bits /= 256;
  }
}

using off_trace_mapt =
  std::unordered_map<std::string, const goto_programt::instructiont *>;

// A store through a pointer with several targets makes one step per target;
// the one the trace takes is the input (#10315). A step at another instruction
// that reads an off-trace nondet, e.g. the phi after an untaken branch, does
// not emit it. Returns whether the step is on the trace.
static bool track_on_trace(
  const symex_target_equationt::SSA_stept &step,
  const std::vector<expr2tc> &nondets,
  smt_convt &smt_conv,
  off_trace_mapt &off_trace,
  std::unordered_set<std::string> &seen_nondets)
{
  const goto_programt::instructiont *const pc = &*step.source.pc;
  const bool on_trace = smt_conv.l_get(step.guard).is_true();
  for (const expr2tc &nondet_expr : nondets)
  {
    const std::string &name = to_symbol2t(nondet_expr).thename.as_string();
    if (!on_trace)
    {
      off_trace.emplace(name, pc);
      continue;
    }
    const auto it = off_trace.find(name);
    if (it != off_trace.end() && it->second != pc)
      seen_nondets.insert(name);
  }
  return on_trace;
}

static collected_nondet_value model_value(
  const std::string &name,
  const expr2tc &nondet_expr,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  // Get concrete value, model-completing unconstrained aggregate
  // components to zero so witnesses render with all fields present
  // and consistent across the witness set. `nondet_expr` is the live
  // root for re-querying any nested aggregate the backend left
  // unexpanded (e.g. Z3 returns `{ .c=N, .i=member(sym).i }` for a
  // struct whose nested `.i` field is itself a struct).
  collected_nondet_value val;
  val.symbol_name = name;
  val.symbol_expr = nondet_expr;
  val.value_expr = zero_fill_aggregate(
    nondet_expr->type,
    smt_conv.get(nondet_expr),
    nondet_expr,
    target,
    smt_conv);
  val.type = val.value_expr->type;
  return val;
}

static bool is_library_source(const std::string &file_path)
{
  // System library nondets (stdin, stdout, stderr, etc.), and likewise
  // nondets from ESBMC's own library and operational models, e.g. the
  // uninitialised `errno` global in libc/library/stdlib.c.
  return has_prefix(file_path, "/usr/include/") ||
         has_prefix(file_path, "/lib/") || has_prefix(file_path, "/opt/") ||
         file_operations::is_bundled_source(file_path);
}

static std::vector<collected_nondet_value> collect_trace_nondets(
  const symex_target_equationt &target,
  smt_convt &smt_conv,
  bool harness_inputs_only,
  std::unordered_set<std::string> &off_trace_names)
{
  std::vector<collected_nondet_value> results;
  std::unordered_set<std::string> seen_nondets;
  off_trace_mapt off_trace;

  for (auto const &SSA_step : target.SSA_steps)
  {
    if (SSA_step.ignore)
      continue;

    if (SSA_step.is_assignment())
    {
      std::vector<expr2tc> nondets =
        symex_slicet::get_nondet_symbols(SSA_step.rhs);
      if (nondets.empty())
        continue;

      if (!track_on_trace(SSA_step, nondets, smt_conv, off_trace, seen_nondets))
        continue;

      const std::string file_path =
        SSA_step.source.pc->location.file().as_string();
      if (
        harness_inputs_only &&
        SSA_step.source.pc->location.function() == "__VERIFIER_nondet_memory" &&
        file_operations::is_bundled_source(file_path))
      {
        for (const expr2tc &nondet_expr : nondets)
        {
          const std::string name = to_symbol2t(nondet_expr).thename.as_string();
          if (seen_nondets.insert(name).second)
            collect_nondet_bytes(nondet_expr, target, smt_conv, results);
        }
        continue;
      }

      const bool is_input =
        // Nondet initialisation of an uninitialised local (inserted by
        // mark_decl_as_non_det) is not a program input: the test harness
        // only feeds values to __VERIFIER_nondet_*() calls, so emitting it
        // would shift every following input.
        !(harness_inputs_only &&
          SSA_step.source.pc->location.get_bool("#decl_nondet")) &&
        !is_library_source(file_path);

      // A skipped nondet stays seen: it can reappear in a later struct
      // literal, e.g. a model-set member of a struct the program then writes.
      if (!is_input)
      {
        for (const expr2tc &nondet_expr : nondets)
          seen_nondets.insert(to_symbol2t(nondet_expr).thename.as_string());
        continue;
      }

      for (const expr2tc &nondet_expr : nondets)
      {
        const std::string name = to_symbol2t(nondet_expr).thename.as_string();
        if (!seen_nondets.insert(name).second)
          continue;

        results.push_back(model_value(name, nondet_expr, target, smt_conv));
      }
    }
  }
  for (const auto &[name, pc] : off_trace)
    off_trace_names.insert(name);
  return results;
}

// Shared nondet collection logic (used by both TestComp and CTest)
std::vector<collected_nondet_value> collect_nondet_values(
  const symex_target_equationt &target,
  smt_convt &smt_conv,
  bool harness_inputs_only)
{
  std::unordered_set<std::string> off_trace_names;
  return collect_trace_nondets(
    target, smt_conv, harness_inputs_only, off_trace_names);
}

// Symex numbers its nondets in creation order, i.e. in call order.
static unsigned long nondet_number(const std::string &name)
{
  const size_t digits = name.find_last_not_of("0123456789") + 1;
  return digits < name.size() ? std::stoul(name.substr(digits)) : ULONG_MAX;
}

static bool has_padding(const type2tc &type)
{
  if (is_array_type(type))
    return has_padding(to_array_type(type).subtype);
  if (!is_struct_type(type) && !is_union_type(type))
    return false;
  const auto &names = struct_union_member_names(type);
  const auto &members = struct_union_members(type);
  return std::any_of(
           names.begin(),
           names.end(),
           [](const irep_idt &n) { return is_padding_name(n.as_string()); }) ||
         std::any_of(members.begin(), members.end(), has_padding);
}

/// Whether `expr` depends on what padding holds: it reads a padding member, or
/// a union that holds one, or gives an object with padding to an operation that
/// does more than select from it or copy it, e.g. a cast to an integer.
static bool reads_padding(
  const expr2tc &expr,
  std::unordered_set<expr2tc, irep2_hash> &visited)
{
  if (!expr || !visited.insert(expr).second)
    return false;
  bool moves = false;
  switch (expr->expr_id)
  {
  case expr2t::address_of_id:
    return false;
  case expr2t::member_id:
  {
    const member2t &m = to_member2t(expr);
    if (
      is_padding_name(m.member.as_string()) ||
      (is_union_type(m.source_value) && has_padding(m.source_value->type)))
      return true;
  }
    [[fallthrough]];
  case expr2t::index_id:
  case expr2t::if_id:
  case expr2t::with_id:
  case expr2t::constant_struct_id:
  case expr2t::constant_array_id:
  case expr2t::constant_array_of_id:
    moves = true;
    break;
  default:
    break;
  }
  bool found = false;
  expr->foreach_operand([&](const expr2tc &e) {
    found = found || (e && !moves && has_padding(e->type)) ||
            reads_padding(e, visited);
  });
  return found;
}

static void mark_padding_read(
  std::vector<collected_nondet_value> &inputs,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  if (
    std::none_of(
      inputs.begin(), inputs.end(), [](const collected_nondet_value &v) {
        return has_padding(v.type);
      }))
    return;
  std::unordered_set<expr2tc, irep2_hash> visited;
  const bool read = std::any_of(
    target.SSA_steps.begin(), target.SSA_steps.end(), [&](const auto &step) {
      return !step.ignore && smt_conv.l_get(step.guard).is_true() &&
             reads_padding(
               step.is_assignment() ? step.rhs : step.cond, visited);
    });
  for (collected_nondet_value &v : inputs)
    v.padding_read = read;
}

/// How a witness prints a pointer of type `type`, `offset` bytes into the
/// object that `model`, the solver's value for it, points to. That value can
/// name a whole member or element where the pointer is somewhere inside it.
static expr2tc
printed_pointer(const expr2tc &model, const BigInt &offset, const type2tc &type)
{
  expr2tc base = model;
  BigInt printed = 0;
  if (is_address_of2t(model))
  {
    expr2tc object = to_address_of2t(model).ptr_obj;
    expr2tc inside = compute_pointer_offset(object);
    simplify(inside);
    if (is_constant_int2t(inside))
      printed = to_constant_int2t(inside).value;
    if (printed != offset)
      while (is_index2t(object) || is_member2t(object))
        object = is_index2t(object) ? to_index2t(object).source_value
                                    : to_member2t(object).source_value;
    base = address_of2tc(object->type, object);
  }
  if (printed == offset)
    // pointer_logict types an address as a pointer to the pointer's own type.
    return is_address_of2t(model)
             ? address_of2tc(
                 to_pointer_type(type).subtype, to_address_of2t(model).ptr_obj)
             : model;
  const type2tc bytes = pointer_type2tc(char_type2());
  const expr2tc moved = add2tc(
    bytes, typecast2tc(bytes, base), constant_int2tc(get_int64_type(), offset));
  return type == bytes ? moved : typecast2tc(type, moved);
}

/// `value` with each pointer in it as the model has it; model_value leaves them
/// NULL. Adds to `same` the conditions under which `root` holds these pointers:
/// several addresses print alike, so they cannot be told from the value.
static expr2tc read_pointers(
  const expr2tc &root,
  const expr2tc &value,
  smt_convt &smt_conv,
  std::vector<expr2tc> &same)
{
  if (is_pointer_type(root))
  {
    const type2tc part_type = get_int_type(ptraddr_type2()->get_width());
    std::vector<expr2tc> parts = {
      pointer_object2tc(part_type, root), pointer_offset2tc(part_type, root)};
    if (config.ansi_c.cheri)
      parts.push_back(pointer_capability2tc(part_type, root));
    std::vector<expr2tc> held;
    for (const expr2tc &part : parts)
    {
      held.push_back(smt_conv.get_by_ast(part));
      if (!held.back() || !is_constant_int2t(held.back()))
      {
        // The model leaves it free.
        same.push_back(equality2tc(root, value));
        return value;
      }
    }
    for (size_t i = 0; i < parts.size(); ++i)
      same.push_back(equality2tc(parts[i], held[i]));
    const expr2tc model =
      is_index2t(root) ? smt_conv.get(root) : smt_conv.get_by_ast(root);
    return printed_pointer(model, to_constant_int2t(held[1]).value, root->type);
  }

  if (is_constant_struct2t(value))
  {
    const struct_type2t &type = to_struct_type(value->type);
    std::vector<expr2tc> members = to_constant_struct2t(value).datatype_members;
    for (size_t i = 0; i < members.size(); ++i)
      members[i] = read_pointers(
        member2tc(type.members[i], root, type.member_names[i]),
        members[i],
        smt_conv,
        same);
    return constant_struct2tc(value->type, members);
  }

  if (
    is_constant_array2t(value) &&
    !is_number_type(to_array_type(value->type).subtype))
  {
    const type2tc &subtype = to_array_type(value->type).subtype;
    std::vector<expr2tc> elems = to_constant_array2t(value).datatype_members;
    for (size_t i = 0; i < elems.size(); ++i)
      elems[i] = read_pointers(
        index2tc(subtype, root, gen_ulong(i)), elems[i], smt_conv, same);
    return constant_array2tc(value->type, elems);
  }

  if (is_with2t(value))
  {
    const with2t &with = to_with2t(value);
    return with2tc(
      value->type,
      read_pointers(root, with.source_value, smt_conv, same),
      with.update_field,
      read_pointers(
        index2tc(to_array_type(value->type).subtype, root, with.update_field),
        with.update_value,
        smt_conv,
        same));
  }

  return value;
}

std::vector<collected_nondet_value> collect_enumeration_inputs(
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  // A nondet the first pass skipped as a library input stays eligible: the
  // program can pass its own input to an operational model, e.g. isdigit(c).
  std::unordered_set<std::string> seen;
  std::vector<collected_nondet_value> results =
    collect_trace_nondets(target, smt_conv, false, seen);
  for (const collected_nondet_value &v : results)
    seen.insert(v.symbol_name);

  // Symex can propagate a nondet call's result into the claim and slice away
  // its only assignment, e.g. a store into an array that is never read whole
  // (#10920); find such inputs where the formula uses them.
  // A branch condition reaches the claim only through its guard symbol.
  std::unordered_set<expr2tc, irep2_hash> symbols;
  for (const auto &step : target.SSA_steps)
  {
    if (
      step.ignore ||
      is_library_source(step.source.pc->location.file().as_string()) ||
      !smt_conv.l_get(step.guard).is_true())
      continue;
    if (step.is_assume() || step.is_assert())
      get_symbols(step.cond, symbols);
    else if (
      step.is_assignment() &&
      to_symbol2t(step.lhs).thename == "goto_symex::guard")
      get_symbols(step.rhs, symbols);
  }
  for (const expr2tc &sym : symbols)
  {
    const std::string &name = to_symbol2t(sym).thename.as_string();
    if (has_prefix(name, "nondet$") && seen.insert(name).second)
      results.push_back(model_value(name, sym, target, smt_conv));
  }
  std::stable_sort(
    results.begin(),
    results.end(),
    [](const collected_nondet_value &a, const collected_nondet_value &b) {
      return nondet_number(a.symbol_name) < nondet_number(b.symbol_name);
    });
  for (const expr2tc &part : uninitialised_heap_reads(target, smt_conv))
    results.push_back(model_value(from_expr(part), part, target, smt_conv));
  mark_padding_read(results, target, smt_conv);
  for (collected_nondet_value &v : results)
    v.value_expr =
      read_pointers(v.symbol_expr, v.value_expr, smt_conv, v.same_pointers);
  return results;
}

/// Whether `sym` holds `value`, leaving pointers out (read_pointers), and
/// padding unless the run depends on it.
static expr2tc
same_value(const expr2tc &sym, const expr2tc &value, bool padding_read)
{
  if (is_floatbv_type(sym->type))
  {
    const constant_floatbv2t *fbv = try_to_constant_floatbv2t(value);
    if (fbv && fbv->value.is_NaN())
      return isnan2tc(sym);
    type2tc bv_type = get_uint_type(sym->type->get_width());
    return equality2tc(bitcast2tc(bv_type, sym), bitcast2tc(bv_type, value));
  }

  if (is_pointer_type(sym->type))
    return gen_true_expr();

  // read_sparse_array: two inputs that agree on the elements read are the same.
  if (is_read_sparsely(sym->type))
  {
    const type2tc &subtype = to_array_type(sym->type).subtype;
    expr2tc conj = gen_true_expr();
    for (expr2tc v = value; is_with2t(v); v = to_with2t(v).source_value)
      conj = and2tc(
        conj,
        same_value(
          index2tc(subtype, sym, to_with2t(v).update_field),
          to_with2t(v).update_value,
          padding_read));
    return conj;
  }

  // An SMT array has more indices than the C array, so a whole-array
  // disequality can be met outside its bounds (#10920).
  if (is_array_type(sym->type) && is_constant_array2t(value))
  {
    const type2tc &subtype = to_array_type(sym->type).subtype;
    const std::vector<expr2tc> &elems =
      to_constant_array2t(value).datatype_members;
    expr2tc conj = gen_true_expr();
    for (size_t i = 0; i < elems.size(); ++i)
      conj = and2tc(
        conj,
        same_value(
          index2tc(subtype, sym, gen_ulong(i)), elems[i], padding_read));
    return conj;
  }

  if (is_struct_type(sym->type) && is_constant_struct2t(value))
  {
    const struct_type2t &st = to_struct_type(sym->type);
    const std::vector<expr2tc> &members =
      to_constant_struct2t(value).datatype_members;
    expr2tc conj = gen_true_expr();
    for (size_t i = 0; i < members.size(); ++i)
      if (padding_read || !is_padding_name(st.member_names[i].as_string()))
        conj = and2tc(
          conj,
          same_value(
            member2tc(st.members[i], sym, st.member_names[i]),
            members[i],
            padding_read));
    return conj;
  }

  return equality2tc(sym, value);
}

expr2tc make_blocking_expr(const std::vector<collected_nondet_value> &nondets)
{
  // No nondet inputs collected: return a literal `false` so the caller's
  // re-solve immediately reports UNSAT and the enumeration loop terminates.
  if (nondets.empty())
    return gen_false_expr();

  // Build NOT (sym_1 == val_1 AND sym_2 == val_2 AND ...).
  //
  // Floatbv nondets need special handling on two fronts:
  //
  // (a) ESBMC lowers floatbv equality to SMT `fp.eq`, which is IEEE-754
  //     quiet equality — notably `fp.eq(NaN, NaN) = false`. A plain
  //     equality blocking clause therefore collapses to `false` when
  //     the model picks NaN, and the negation becomes a tautology that
  //     blocks nothing — duplicate witnesses, or non-termination under
  //     --max-witnesses=0.
  //
  // (b) If the model picks NaN, we want to block the entire NaN class
  //     (all 2^(mantissa-1) NaN bit patterns), not just one. Otherwise
  //     a user setting --max-witnesses=N quickly fills the witness set
  //     with bit-distinct NaNs that all render identically as "-NAN".
  //
  // So: if the witnessed value is NaN, block `isnan(sym)` directly. For
  // any other float value compare bit patterns via bitcast to an
  // unsigned bv of the same width — structural equality, distinguishing
  // +0 from -0 and finite values exactly.
  expr2tc conj;
  for (const auto &n : nondets)
  {
    expr2tc eq = same_value(n.symbol_expr, n.value_expr, n.padding_read);
    for (const expr2tc &pointer : n.same_pointers)
      eq = and2tc(eq, pointer);
    conj = conj ? expr2tc(and2tc(conj, eq)) : eq;
  }
  return not2tc(conj);
}

// TestComp XML generation
void generate_testcase(
  const std::string &file_name,
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  /* Unfortunately, TestCov rely on checking for '<!DOCTYPE test' and as Boost
   * Property Tree is not a proper XML generator... it does not support this */

  std::ofstream test_case(file_name);
  test_case << R"(<?xml version="1.0" encoding="UTF-8" standalone="no"?>)"
            << "\n";
  test_case
    << R"(<!DOCTYPE testcase PUBLIC "+//IDN sosy-lab.org//DTD test-format testcase 1.1//EN" "https://sosy-lab.org/test-format/testcase-1.1.dtd">)"
    << "\n";
  test_case << R"(<testcase coversError="true">)"
            << "\n";

  // Use the SHARED collection logic
  auto collected_values = collect_nondet_values(target, smt_conv, true);

  // Output collected values to XML
  for (const auto &val : collected_values)
  {
    auto value_expr = val.value_expr;

    if (is_constant_int2t(value_expr))
      test_case << fmt::format(
        "<input>{}</input>\n", to_constant_int2t(value_expr).value);
    else if (is_constant_floatbv2t(value_expr))
    {
      // Print enough digits to read back as the same value: fmt's shortest
      // form for float and double, max_digits10 for other widths.
      const ieee_floatt &fv = to_constant_floatbv2t(value_expr).value;
      const bool finite = !fv.is_NaN() && !fv.is_infinity();
      std::string text;
      if (finite && fv.spec == ieee_float_spect::single_precision())
        text = fmt::format("{}", fv.to_float());
      else if (finite && fv.spec == ieee_float_spect::double_precision())
        text = fmt::format("{}", fv.to_double());
      else
      {
        format_spect spec;
        spec.precision = ceil((fv.spec.f + 1) * log10(2.0));
        text = fv.format(spec);
      }
      test_case << fmt::format("<input>{}</input>\n", text);
    }
    else if (is_constant_bool2t(value_expr))
      test_case << fmt::format(
        "<input>{}</input>\n",
        to_constant_bool2t(value_expr).value ? "1" : "0");
  }

  test_case << "</testcase>";
  test_case.close();
}
