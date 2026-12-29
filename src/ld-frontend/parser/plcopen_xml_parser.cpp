#include <ld-frontend/parser/plcopen_xml_parser.h>
#include <pugixml.hpp>
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>

// -----------------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------------

static LdLocation
loc_from_node(const pugi::xml_node &n, const std::string &file)
{
  LdLocation loc;
  loc.file = file;
  // PLCopen XML does not standardise source coordinates; use the
  // lineNumber/columnNumber attributes when present.
  if (auto line_attr = n.attribute("lineNumber"))
    loc.line = static_cast<unsigned>(line_attr.as_uint());
  if (auto col_attr = n.attribute("columnNumber"))
    loc.col = static_cast<unsigned>(col_attr.as_uint());
  return loc;
}

static std::string text_or_attr(
  const pugi::xml_node &n,
  const char *attr_name,
  const char *child_name = nullptr)
{
  if (auto a = n.attribute(attr_name))
    return a.as_string();
  if (child_name)
    if (auto c = n.child(child_name))
      return c.child_value();
  return {};
}

// -----------------------------------------------------------------------
// PlcopenXmlParser
// -----------------------------------------------------------------------

VarKind
PlcopenXmlParser::var_kind_from_string(const std::string &s, bool derived)
{
  static const std::unordered_map<std::string, VarKind> table = {
    {"BOOL", VarKind::BOOL},
    {"INT", VarKind::INT},
    {"DINT", VarKind::DINT},
    {"TIME", VarKind::TIME},
    {"REAL", VarKind::REAL},
    {"LREAL", VarKind::LREAL},
  };
  auto it = table.find(s);
  if (it != table.end())
    return it->second;
  // A derived type names a function-block instance. Any other type the table
  // lacks (unsigned, 8-bit or 64-bit integers, bit strings, strings, arrays,
  // structures) has no kind; reading it as BOOL would verify a different
  // program.
  if (!derived)
    throw UnsupportedConstructError("type " + s, 2);
  return VarKind::BOOL;
}

// Whether a negated="..." attribute negates. Vendors spell it "true"/"false",
// as xs:boolean "1"/"0", or repeat the attribute name; anything else is refused
// rather than read as "not negated".
static bool negation_from_attribute(const std::string &s)
{
  if (s == "negated" || s == "true" || s == "1")
    return true;
  if (s.empty() || s == "false" || s == "0")
    return false;
  throw UnsupportedConstructError("negated=\"" + s + "\"", 2);
}

// Accepts both the element name (NormallyClosedContact) and the value of a
// negated="..." attribute.
ContactKind PlcopenXmlParser::contact_kind_from_string(const std::string &s)
{
  if (s == "NormallyClosedContact")
    return ContactKind::NormallyClosed;
  if (s == "NormallyOpenContact" || s == "contact" || s == "Contact")
    return ContactKind::NormallyOpen;
  return negation_from_attribute(s) ? ContactKind::NormallyClosed
                                    : ContactKind::NormallyOpen;
}

// PLCopen writes the transition-sensing kind as edge="rising|falling"; some
// vendors emit the IEC operator letter (P/N) or "positive"/"negative".
static ContactEdge contact_edge_from_string(const std::string &s)
{
  if (s == "rising" || s == "positive" || s == "R" || s == "P")
    return ContactEdge::Rising;
  if (s == "falling" || s == "negative" || s == "F" || s == "N")
    return ContactEdge::Falling;
  if (s.empty() || s == "none")
    return ContactEdge::None;
  throw UnsupportedConstructError("edge=\"" + s + "\"", 2);
}

static CoilKind coil_kind_of(const std::string &s)
{
  if (s == "set" || s == "SetCoil")
    return CoilKind::Set;
  if (s == "reset" || s == "ResetCoil")
    return CoilKind::Reset;
  if (s == "coil" || s == "Coil" || s == "none")
    return CoilKind::Output;
  throw UnsupportedConstructError("coil kind \"" + s + "\"", 2);
}

CoilKind PlcopenXmlParser::coil_kind_from_string(const std::string &s)
{
  return coil_kind_of(s);
}

static std::string coil_kind_attribute(const pugi::xml_node &n)
{
  std::string kind = text_or_attr(n, "kind", nullptr);
  if (kind.empty())
    kind = text_or_attr(n, "storage", nullptr);
  return kind == "none" ? std::string() : kind;
}

static void note_derived_type(VarDecl &v, bool derived, const std::string &type)
{
  if (derived)
    v.derived_type = type;
}

// A negated or transition-sensing coil (IEC 61131-3 Table 76) is not modeled;
// reading it as a plain coil would store the opposite value or the wrong edge.
static void
require_plain_coil(bool negated, ContactEdge edge, const std::string &var)
{
  if (negated || edge != ContactEdge::None)
    throw UnsupportedConstructError(
      "coil (var=" + var + ") with a negated or edge attribute", 2);
}

// std::stable_sort needs a strict weak ordering. The sink order compares
// coordinates within a tolerance, which is not transitive when rows lie less
// than 10 apart in a chain, so the sort would be undefined. Such a layout has
// no defined sink order and is refused.
template <typename Less>
static void require_total_order(const std::vector<int> &items, Less before)
{
  for (int a : items)
    for (int b : items)
      for (int c : items)
      {
        const bool less_chain = before(a, b) && before(b, c) && !before(a, c);
        const bool equal_chain = !before(a, b) && !before(b, a) &&
                                 !before(b, c) && !before(c, b) &&
                                 (before(a, c) || before(c, a));
        if (less_chain || equal_chain)
          throw UnsupportedConstructError(
            "coils in rows less than 10 units apart in a chain", 2);
      }
}

// Appends the variables the resolver invented, refusing one that a declared
// variable already uses.
static void append_synthesized(
  std::vector<VarDecl> &variables,
  std::vector<VarDecl> &synthesized)
{
  std::set<std::string> declared;
  for (const auto &v : variables)
    declared.insert(v.name);
  for (auto &v : synthesized)
  {
    if (declared.count(v.name))
      throw UnsupportedConstructError(
        "variable " + v.name + " clashes with a name the resolver generates",
        2);
    variables.push_back(std::move(v));
  }
  synthesized.clear();
}

static FBKind fb_kind_of(const std::string &s);
static void check_known_pins(
  const pugi::xml_node &block,
  FBKind kind,
  const std::string &type_name,
  const std::string &instance);
static bool
literal_to_ticks(const std::string &text, unsigned interval_ms, long long &out);

FBKind PlcopenXmlParser::fb_kind_from_string(const std::string &s)
{
  return fb_kind_of(s);
}

// -----------------------------------------------------------------------
// Variable declaration parsing
// -----------------------------------------------------------------------

static void classify_address(VarDecl &v, const std::string &addr)
{
  if (addr.size() < 2 || addr[0] != '%')
    return;
  switch (toupper(static_cast<unsigned char>(addr[1])))
  {
  case 'I':
    v.is_input = true;
    break;
  case 'Q':
    v.is_output = true;
    break;
  case 'M':
    v.shared = true;
    break;
  }
}

VarDecl PlcopenXmlParser::parse_var_decl(const void *node_ptr)
{
  const auto &n = *static_cast<const pugi::xml_node *>(node_ptr);
  VarDecl v;
  v.name = n.attribute("name").as_string();
  // <type><BOOL/>, <INT/>, etc. or <type><derived name="MyType"/>.
  auto type_node = n.child("type");
  std::string type_str;
  bool derived = false;
  if (auto first = type_node.first_child(); !first.empty())
  {
    std::string tag = first.name();
    type_str = (tag == "derived") ? first.attribute("name").as_string() : tag;
    derived = tag == "derived";
  }
  if (type_str.empty())
    type_str = "BOOL";
  v.kind = var_kind_from_string(type_str, derived);
  note_derived_type(v, derived, type_str);
  v.loc = loc_from_node(n, source_file_);

  // <initialValue><simpleValue value="2"/></initialValue>. Without this a
  // declared timer preset reads as zero, which makes TON fire immediately and
  // TOF never hold — a silently wrong model rather than a diagnosable one.
  if (auto init = n.child("initialValue").child("simpleValue"))
  {
    const std::string text = init.attribute("value").as_string("");
    long long value = 0;
    if (text == "TRUE" || text == "true")
      v.init_value = 1;
    else if (text == "FALSE" || text == "false")
      v.init_value = 0;
    else if (literal_to_ticks(text, scan_interval_ms_, value))
      v.init_value = value;
    else if (!text.empty())
      throw UnsupportedConstructError(
        "initial value '" + text + "' of " + v.name, 2);
  }

  // OpenPLC / CONTROLLINO export all variables as <localVars> with hardware
  // addresses: %IX... = physical input, %QX... = physical output.
  // Use the address attribute to set is_input / is_output when the parent
  // tag does not already encode direction (inputVars / outputVars).
  classify_address(v, n.attribute("address").as_string(""));

  return v;
}

// The variable wired to the first of `ports` a textual block names. CODESYS
// spells the CTD load pin LOAD where IEC 61131-3 says LD.
static std::string formal_var(
  const pugi::xml_node &block,
  std::initializer_list<const char *> ports)
{
  for (const char *port : ports)
    for (auto var : block.children("variable"))
      if (std::string(var.attribute("formalParameter").as_string()) == port)
        return var.child_value();
  return {};
}

// -----------------------------------------------------------------------
// Rung element parsing
// -----------------------------------------------------------------------

RungElement PlcopenXmlParser::parse_rung_element(const void *node_ptr)
{
  const auto &n = *static_cast<const pugi::xml_node *>(node_ptr);
  const std::string tag = n.name();
  RungElement elem;
  elem.loc = loc_from_node(n, source_file_);

  if (
    tag == "contact" || tag == "Contact" || tag == "NormallyOpenContact" ||
    tag == "NormallyClosedContact")
  {
    elem.kind = RungElementKind::Contact;
    std::string neg = text_or_attr(n, "negated", nullptr);
    elem.contact.kind = contact_kind_from_string(neg.empty() ? tag : neg);
    elem.contact.edge =
      contact_edge_from_string(text_or_attr(n, "edge", nullptr));
    // Variable connected to the contact
    if (auto var_node = n.child("variable"))
      elem.contact.variable = var_node.child_value();
    else
      elem.contact.variable = text_or_attr(n, "variable", "variable");
    elem.contact.loc = elem.loc;
    return elem;
  }

  if (tag == "coil" || tag == "Coil" || tag == "SetCoil" || tag == "ResetCoil")
  {
    elem.kind = RungElementKind::Coil;
    // PLCopen XML encodes coil kind either as the tag name (SetCoil/ResetCoil)
    // or as a "kind" attribute on a generic <coil kind="set|reset"/> element.
    const std::string kind_str = coil_kind_attribute(n);
    elem.coil.kind = coil_kind_from_string(kind_str.empty() ? tag : kind_str);
    if (auto var_node = n.child("variable"))
      elem.coil.variable = var_node.child_value();
    else
      elem.coil.variable = text_or_attr(n, "variable", "variable");
    elem.coil.loc = elem.loc;
    require_plain_coil(
      negation_from_attribute(text_or_attr(n, "negated", nullptr)),
      contact_edge_from_string(text_or_attr(n, "edge", nullptr)),
      elem.coil.variable);
    return elem;
  }

  if (tag == "block" || tag == "Block")
  {
    const std::string fb_type = text_or_attr(n, "typeName", "typeName");
    FBKind kind = fb_kind_from_string(fb_type);
    const std::string inst = text_or_attr(n, "instanceName", "instanceName");
    check_known_pins(n, kind, fb_type, inst);

    auto get_var = [&](const char *port) -> std::string {
      for (auto var : n.children("variable"))
        if (std::string(var.attribute("formalParameter").as_string()) == port)
          return var.child_value();
      return {};
    };

    switch (kind)
    {
    case FBKind::TON:
    case FBKind::TOF:
    case FBKind::TP:
      elem.kind = RungElementKind::TimerFB;
      elem.timer_fb.kind = kind;
      elem.timer_fb.instance_name = inst;
      elem.timer_fb.IN_var = get_var("IN");
      elem.timer_fb.PT_var = get_var("PT");
      elem.timer_fb.Q_var = get_var("Q");
      elem.timer_fb.ET_var = get_var("ET");
      elem.timer_fb.loc = elem.loc;
      return elem;

    case FBKind::CTU:
    case FBKind::CTD:
      elem.kind = RungElementKind::CounterFB;
      elem.counter_fb.kind = kind;
      elem.counter_fb.instance_name = inst;
      elem.counter_fb.CU_var = get_var("CU");
      elem.counter_fb.CD_var = get_var("CD");
      elem.counter_fb.R_var = get_var("R");
      elem.counter_fb.LD_var = formal_var(n, {"LD", "LOAD"});
      elem.counter_fb.PV_var = get_var("PV");
      elem.counter_fb.Q_var = get_var("Q");
      elem.counter_fb.CV_var = get_var("CV");
      elem.counter_fb.loc = elem.loc;
      return elem;

    case FBKind::R_TRIG:
    case FBKind::F_TRIG:
      elem.kind = RungElementKind::EdgeFB;
      elem.edge_fb.kind = kind;
      elem.edge_fb.instance_name = inst;
      elem.edge_fb.CLK_var = get_var("CLK");
      elem.edge_fb.Q_var = get_var("Q");
      elem.edge_fb.loc = elem.loc;
      return elem;

    default:
      break;
    }

    // Arithmetic FB
    elem.kind = RungElementKind::ArithFB;
    elem.arith_fb.kind = kind;
    elem.arith_fb.instance_name = inst;
    elem.arith_fb.IN1_var = get_var("IN1");
    elem.arith_fb.IN2_var = get_var("IN2");
    elem.arith_fb.OUT_var = get_var("OUT");
    elem.arith_fb.loc = elem.loc;
    return elem;
  }

  throw UnsupportedConstructError(tag, 2);
}

// -----------------------------------------------------------------------
// Rung / network parsing
// -----------------------------------------------------------------------

// A textual rung's block reads its pins from named variables, so contacts in
// the same rung would not gate it and a coil would not see its Q.
static void reject_block_with_power_flow(const RungNode &rung)
{
  bool has_block = false, has_power_flow = false;
  for (const RungElement &e : rung.elements)
  {
    if (e.kind == RungElementKind::Contact || e.kind == RungElementKind::Coil)
      has_power_flow = true;
    else
      has_block = true;
  }
  if (has_block && has_power_flow)
    throw UnsupportedConstructError(
      "block in a textual rung with contacts or coils", 2);
}

RungNode PlcopenXmlParser::parse_rung(const void *node_ptr)
{
  const auto &n = *static_cast<const pugi::xml_node *>(node_ptr);
  RungNode rung;
  rung.id = text_or_attr(n, "localId", "localId");
  rung.loc = loc_from_node(n, source_file_);

  for (auto child : n.children())
  {
    if (child.type() != pugi::node_element)
      continue;
    rung.elements.push_back(parse_rung_element(&child));
  }
  reject_block_with_power_flow(rung);
  return rung;
}
// -----------------------------------------------------------------------
// Graphical LD (tc6_0201) resolver
// -----------------------------------------------------------------------
// In graphical PLCopen XML the ladder logic is encoded as a connection
// graph: each element carries a localId and its inputs are listed as
// <connection refLocalId="..."/> children.  The textual <rung> wrapper is
// absent.  The graph is resolved by enumerating every simple path from a
// leftPowerRail to each sink (a coil, or the enable pin of a function
// block); each path is a series contact chain (AND) and the paths reaching
// one sink are alternatives (OR).
//
// Rungs are emitted per sink in the order Beremiz executes them (step 6).
// A function block encountered on a path is emitted just before the first
// sink that consumes it, so a block still observes the values written by the
// rungs drawn above it.
//
// Returns true if the LD body contained graphical elements and rungs
// were successfully extracted; false if this is a textual LD body.

struct GNode
{
  std::string tag;      // "contact", "coil", "leftPowerRail", "block", ...
  std::string var;      // variable name (contacts and coils)
  bool negated = false; // normally-closed contact
  ContactEdge edge = ContactEdge::None;
  std::string storage;                // "set", "reset", or "" for normal coil
  std::string type_name;              // block typeName (TON, CTU, ...)
  std::string instance_name;          // block instanceName
  std::string expression;             // inVariable literal text (T#20s, 5, ...)
  std::map<std::string, int> in_pins; // formalParameter -> source localId
  std::map<std::string, std::string> in_pin_source; // formal -> source's pin
  std::vector<int> feeds; // forward edges (this node feeds these localIds)
  int x = 0, y = 0;       // <position>
  int document_order = 0; // index among the body's children
};

static bool steps_every_scan(const std::string &type_name);

// A wire into a sink from an element the resolver does not model (a
// continuation, a Boolean inVariable, a vendor element, a block whose output
// is not a timer's or counter's Q) would otherwise be dropped as carrying no
// power, leaving the sink driven by fewer paths than the file wires.
static void require_modeled_source(const GNode &g)
{
  const bool block = g.tag == "block" || g.tag == "Block";
  if (block ? !steps_every_scan(g.type_name) : g.tag != "contact")
    throw UnsupportedConstructError(
      block ? g.type_name
            : g.tag + (g.var.empty() ? "" : " (var=" + g.var + ")"),
      2);
}

static std::vector<int>
ids_in_document_order(const std::unordered_map<int, GNode> &nodes)
{
  std::vector<int> ids;
  for (const auto &entry : nodes)
    ids.push_back(entry.first);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return nodes.at(a).document_order < nodes.at(b).document_order;
  });
  return ids;
}

static const std::string &label(const GNode &g)
{
  return g.type_name.empty() ? g.tag : g.type_name;
}

// Parse an IEC 61131-3 duration literal (T#20s, TIME#1m30s, t#500ms) into
// milliseconds.  Returns -1 when the text is not a duration literal.
static long long parse_duration_ms(const std::string &text)
{
  std::string s;
  for (char c : text)
    if (!isspace(static_cast<unsigned char>(c)))
      s += static_cast<char>(toupper(static_cast<unsigned char>(c)));

  size_t hash = s.find('#');
  if (hash == std::string::npos)
    return -1;
  std::string prefix = s.substr(0, hash);
  if (prefix != "T" && prefix != "TIME")
    return -1;

  const std::string body = s.substr(hash + 1);
  long long total = 0;
  size_t i = 0;
  bool any = false;
  while (i < body.size())
  {
    size_t num_start = i;
    while (i < body.size() && (isdigit(static_cast<unsigned char>(body[i])) ||
                               body[i] == '.' || body[i] == '_'))
      ++i;
    if (i == num_start)
      return -1;
    std::string num_text;
    for (size_t k = num_start; k < i; ++k)
      if (body[k] != '_')
        num_text += body[k];

    size_t unit_start = i;
    while (i < body.size() && isalpha(static_cast<unsigned char>(body[i])))
      ++i;
    const std::string unit = body.substr(unit_start, i - unit_start);

    double scale = 0;
    if (unit == "MS")
      scale = 1;
    else if (unit == "S")
      scale = 1000;
    else if (unit == "M")
      scale = 60.0 * 1000;
    else if (unit == "H")
      scale = 3600.0 * 1000;
    else if (unit == "D")
      scale = 24.0 * 3600.0 * 1000;
    else
      return -1;

    total += static_cast<long long>(atof(num_text.c_str()) * scale);
    any = true;
  }
  return any ? total : -1;
}

// The period of a task's interval attribute: IEC `T#...`, or the xs:duration
// `PT0S` some tools write for no period. Any other spelling is refused; reading
// it as 1 ms would shorten every timer preset.
static long long task_interval_ms(const std::string &text)
{
  if (text == "PT0S")
    return 0;
  const long long ms = parse_duration_ms(text);
  if (ms < 0)
    throw UnsupportedConstructError("task interval '" + text + "'", 2);
  return ms;
}

// Resolve an <inVariable> literal to the value the fixed-tick model expects.
// A duration is converted to scan ticks using the configured task interval
// (§3.3: one scan iteration advances time by exactly one tick); anything else
// is read as an integer, written as one or as an integral decimal.  Returns
// false when the text is neither.
static bool
literal_to_ticks(const std::string &raw, unsigned interval_ms, long long &out)
{
  const auto first = raw.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return false;
  const std::string text =
    raw.substr(first, raw.find_last_not_of(" \t\r\n") - first + 1);
  const long long ms = parse_duration_ms(text);
  if (ms >= 0)
  {
    const long long period = interval_ms ? interval_ms : 1;
    // Round up: a preset shorter than one scan still takes one scan to expire.
    out = (ms + period - 1) / period;
    return true;
  }

  // Validate rather than convert-and-catch. A non-numeric preset — a data pin
  // wired to a named variable, or an unparsable <initialValue> — used to
  // terminate the process on std::stoll's std::invalid_argument despite the
  // catch that was here, leaving both callers' fallback paths unreachable.
  // Parsers should not route ordinary "not a number" input through exceptions.
  errno = 0;
  char *end = nullptr;
  const long long v = std::strtoll(text.c_str(), &end, 10);
  if (end == text.c_str() || errno == ERANGE)
    return false;
  if (*end == '\0')
  {
    out = v;
    return true;
  }
  // A prefix is not the value: "1.5" is not 1, and "16#1F" is not 16 (#7389).
  // An integral decimal such as "0.0" is.
  const double d = std::strtod(text.c_str(), &end);
  if (
    *end != '\0' || d != std::trunc(d) ||
    std::fabs(d) >= static_cast<double>(std::numeric_limits<long long>::max()))
    return false;
  out = static_cast<long long>(d);
  return true;
}

// The FB type table is shared between the textual rung parser and the
// graphical resolver, which is a free function and cannot reach the member.
static FBKind fb_kind_of(const std::string &s)
{
  static const std::unordered_map<std::string, FBKind> table = {
    {"TON", FBKind::TON},
    {"TOF", FBKind::TOF},
    {"TP", FBKind::TP},
    {"CTU", FBKind::CTU},
    {"CTD", FBKind::CTD},
    {"R_TRIG", FBKind::R_TRIG},
    {"F_TRIG", FBKind::F_TRIG},
    {"ADD", FBKind::ADD},
    {"SUB", FBKind::SUB},
    {"MUL", FBKind::MUL},
    {"DIV", FBKind::DIV},
    {"MOVE", FBKind::MOVE},
  };
  auto it = table.find(s);
  if (it == table.end())
    throw LdParseError("Unknown FB type: " + s);
  return it->second;
}

// fb_kind_of without the throw, for a caller for which an unrecognised type
// name is a legitimate case (a user-defined FB) rather than a parse error.
static std::optional<FBKind> fb_kind_of_std(const std::string &s)
{
  try
  {
    return fb_kind_of(s);
  }
  catch (const LdParseError &)
  {
    return std::nullopt;
  }
}

// The formalParameter names each block kind declares (IEC 61131-3 §2.5.2.3's
// standard FBs, plus CODESYS's LD/LOAD alias for CTD). A wire whose
// formalParameter is not in this set is otherwise never read, so it is
// rejected here rather than silently dropped.
//
// EN/ENO (the EN/ENO extension IEC 61131-3 §2.5.1.2 allows on any FB call)
// are accepted on every kind but not modelled: a wired EN does not gate
// execution and ENO is never set, same as before this check existed. Listing
// them avoids rejecting a legitimate program over an unrelated typo; the gap
// is unmodelled EN/ENO semantics, not an unrecognised pin.
static const std::unordered_map<FBKind, std::set<std::string>> &
known_pins_table()
{
  static const std::unordered_map<FBKind, std::set<std::string>> table = {
    {FBKind::TON, {"EN", "ENO", "IN", "PT", "Q", "ET"}},
    {FBKind::TOF, {"EN", "ENO", "IN", "PT", "Q", "ET"}},
    {FBKind::TP, {"EN", "ENO", "IN", "PT", "Q", "ET"}},
    {FBKind::CTU, {"EN", "ENO", "CU", "R", "PV", "Q", "CV"}},
    {FBKind::CTD, {"EN", "ENO", "CD", "LD", "LOAD", "PV", "Q", "CV"}},
    {FBKind::R_TRIG, {"EN", "ENO", "CLK", "Q"}},
    {FBKind::F_TRIG, {"EN", "ENO", "CLK", "Q"}},
    {FBKind::ADD, {"EN", "ENO", "IN1", "IN2", "OUT"}},
    {FBKind::SUB, {"EN", "ENO", "IN1", "IN2", "OUT"}},
    {FBKind::MUL, {"EN", "ENO", "IN1", "IN2", "OUT"}},
    {FBKind::DIV, {"EN", "ENO", "IN1", "IN2", "OUT"}},
    {FBKind::MOVE, {"EN", "ENO", "IN1", "OUT"}},
  };
  return table;
}

// Rejects a formalParameter this block kind does not declare, so a
// misspelled or vendor-specific pin name is diagnosed rather than silently
// never read.
static void check_known_pin(
  FBKind kind,
  const std::string &type_name,
  const std::string &instance,
  const std::string &pin)
{
  if (known_pins_table().at(kind).count(pin))
    return;
  throw UnsupportedConstructError(
    type_name + " " + instance + " pin " + pin, 2);
}

// Validates every formalParameter a textual block's <variable> children
// name, out of line so the branches this adds do not inflate its much
// larger callers' own cyclomatic complexity.
static void check_known_pins(
  const pugi::xml_node &block,
  FBKind kind,
  const std::string &type_name,
  const std::string &instance)
{
  for (auto var : block.children("variable"))
  {
    const std::string formal = var.attribute("formalParameter").as_string();
    if (!formal.empty())
      check_known_pin(kind, type_name, instance, formal);
  }
}

// As check_known_pin, for a graphical block whose FBKind may be absent (a
// user-defined FB, which this validation does not cover); a no-op then.
static void check_known_pin_if_std(
  const std::optional<FBKind> &kind,
  const std::string &type_name,
  const std::string &instance,
  const std::string &pin)
{
  if (kind && !pin.empty())
    check_known_pin(*kind, type_name, instance, pin);
}

static std::string trim(const std::string &text)
{
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return "";
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// What each input pin of a block is wired to: an <inVariable>'s expression, or
// another block's output pin named as the graphical resolver names it.
static std::vector<FBInWire> input_wires(const pugi::xml_node &blk)
{
  std::vector<FBInWire> wires;
  for (auto pin : blk.child("inputVariables").children("variable"))
  {
    FBInWire w;
    w.pin = pin.attribute("formalParameter").as_string();
    auto conn = pin.select_node(".//connection").node();
    w.connected = static_cast<bool>(conn);
    auto src = blk.parent().find_child_by_attribute(
      "localId", conn.attribute("refLocalId").as_string("-"));
    const std::string src_tag = src.name();
    const std::string src_pin = conn.attribute("formalParameter").as_string();
    if (src_tag == "inVariable")
      w.source = trim(src.child_value("expression"));
    else if (src_tag == "block" && !src_pin.empty())
    {
      std::string src_inst = src.attribute("instanceName").as_string();
      if (src_inst.empty())
        src_inst = std::string("blk") + src.attribute("localId").as_string();
      w.source = src_inst + "__" + src_pin;
    }
    wires.push_back(w);
  }
  return wires;
}

// A bare identifier names a variable; TRUE/FALSE and typed literals do not.
static bool is_identifier(const std::string &text)
{
  if (text.empty() || text == "TRUE" || text == "FALSE")
    return false;
  if (!isalpha(static_cast<unsigned char>(text[0])) && text[0] != '_')
    return false;
  return text.find('#') == std::string::npos;
}

static bool is_coil_tag(const std::string &t)
{
  return t == "coil" || t == "SetCoil" || t == "ResetCoil";
}

// A coil's storage attribute must name a kind the converter models.
static std::string
checked_storage(const std::string &tag, const std::string &storage)
{
  if (is_coil_tag(tag) && !storage.empty() && storage != "none")
    coil_kind_of(storage);
  return storage;
}

// Only a timer, counter or edge-trigger step assigns the Q a block's power
// flow is named after.
static bool steps_every_scan(const std::string &type_name)
{
  try
  {
    const FBKind k = fb_kind_of(type_name);
    return k == FBKind::TON || k == FBKind::TOF || k == FBKind::TP ||
           k == FBKind::CTU || k == FBKind::CTD || k == FBKind::R_TRIG ||
           k == FBKind::F_TRIG;
  }
  catch (const LdParseError &)
  {
    return false;
  }
}

// Beremiz runs blocks and output variables with a positive executionOrderId
// before the rest; coils it always orders by position (PLCGenerator.py).
static void reject_execution_order(const pugi::xml_node &n)
{
  const std::string t = n.name();
  const bool ordered =
    t == "block" || t == "Block" || t == "outVariable" || t == "inOutVariable";
  if (ordered && n.attribute("executionOrderId").as_int(0) > 0)
    throw UnsupportedConstructError(t + " with an executionOrderId", 2);
}

// Jumps and returns skip networks (IEC 61131-3:2025 8.1.6, Table 72), which the
// single scan loop cannot model; a label is refused as a jump target.
static void reject_execution_control(const std::string &t)
{
  if (t == "jump" || t == "label" || t == "return")
    throw UnsupportedConstructError(t, 2);
}

// Resolve a counter's Boolean control pin (R, LD) to the value it carries: the
// power flow of a contact or block wired to it, or a variable wired to it
// directly. Empty when the pin is unwired.
static std::string control_pin(
  const std::unordered_map<int, GNode> &nodes,
  const std::set<int> &rail_reaches,
  const GNode &block,
  const std::string &instance,
  std::initializer_list<const char *> pins,
  const std::function<std::string(int)> &power_flow)
{
  for (const char *pin : pins)
  {
    auto it = block.in_pins.find(pin);
    if (it == block.in_pins.end() || !nodes.count(it->second))
      continue;
    const int src = it->second;
    const GNode &s = nodes.at(src);
    const std::string what = instance + " pin " + pin;
    const bool is_block = s.tag == "block" || s.tag == "Block";
    if (s.tag != "contact" && !is_block)
    {
      if (is_identifier(s.expression))
        return s.expression;
      throw UnsupportedConstructError(what + " driven by " + s.tag, 2);
    }
    // Unreachable, it would read false in every scan (see step 4).
    if (!rail_reaches.count(src))
      throw UnsupportedConstructError(what + " driven by no power", 2);
    if (is_block && !steps_every_scan(s.type_name))
      throw UnsupportedConstructError(what + " driven by " + s.type_name, 2);
    // A block's power flow is its Q; ENO, CV or ET read as Q would be wrong.
    const auto source = block.in_pin_source.find(pin);
    if (
      is_block &&
      (source == block.in_pin_source.end() || source->second != "Q"))
      throw UnsupportedConstructError(
        what + " driven by " + s.type_name + " output " +
          (source == block.in_pin_source.end() ? "" : source->second),
        2);
    return power_flow(src);
  }
  return "";
}

static bool parse_graphical_ld(
  const pugi::xml_node &ld_body,
  NetworkNode &net,
  const std::string &source_file,
  std::vector<VarDecl> &synth_vars,
  unsigned interval_ms)
{
  // Step 1: collect all top-level elements and detect graphical format.
  // A graphical LD body has <contact>, <coil>, <leftPowerRail> as direct
  // children; a textual LD body has <rung> children.
  bool has_rung = false;
  bool has_graphical = false;
  for (auto child : ld_body.children())
  {
    std::string t = child.name();
    if (t == "rung" || t == "Rung")
      has_rung = true;
    if (t == "leftPowerRail" || t == "contact" || t == "coil")
      has_graphical = true;
  }
  if (has_rung || !has_graphical)
    return false; // textual or empty — handled by existing parse_rung path

  // Step 2: build node table indexed by localId.
  std::unordered_map<int, GNode> nodes;
  for (auto child : ld_body.children())
  {
    std::string t = child.name();
    reject_execution_control(t);
    int lid = child.attribute("localId").as_int(-1);
    if (lid < 0)
      continue;

    reject_execution_order(child);

    GNode g;
    g.tag = t;
    if (auto v = child.child("variable"))
      g.var = v.child_value();
    std::string neg_attr = child.attribute("negated").as_string("");
    g.negated = negation_from_attribute(neg_attr);
    g.edge = contact_edge_from_string(child.attribute("edge").as_string(""));

    std::string storage_attr = child.attribute("storage").as_string("");
    if (storage_attr.empty())
    {
      if (t == "SetCoil")
        storage_attr = "set";
      if (t == "ResetCoil")
        storage_attr = "reset";
    }
    g.storage = checked_storage(t, storage_attr);
    g.x = child.child("position").attribute("x").as_int(0);
    g.y = child.child("position").attribute("y").as_int(0);

    if (t == "block" || t == "Block")
    {
      g.type_name = child.attribute("typeName").as_string("");
      g.instance_name = child.attribute("instanceName").as_string("");
      // A user-defined FB's type name is not in FBKind; its std_kind is
      // empty and check_known_pin skips it, since its pins are validated
      // from its own interface via the ST body translator, not this table.
      std::optional<FBKind> std_kind = fb_kind_of_std(g.type_name);
      // Record each input pin's source so data pins (PT, PV) can be resolved
      // without turning them into power-flow edges.
      for (auto pin : child.child("inputVariables").children("variable"))
      {
        const std::string formal =
          pin.attribute("formalParameter").as_string("");
        check_known_pin_if_std(std_kind, g.type_name, g.instance_name, formal);
        auto conn = pin.select_node(".//connection").node();
        const int src = conn.attribute("refLocalId").as_int(-1);
        if (!formal.empty() && src >= 0)
        {
          g.in_pins[formal] = src;
          g.in_pin_source[formal] =
            conn.attribute("formalParameter").as_string("");
        }
      }
    }

    if (t == "inVariable")
      g.expression = child.child_value("expression");

    g.document_order = static_cast<int>(nodes.size());
    nodes[lid] = g;
  }

  // Step 3: build forward edges from backward (refLocalId) edges.  Only
  // power-flow connections become edges: a block's data pins (PT, PV) feed
  // values, not power, and must not create rung paths through the block.
  static const std::set<std::string> enable_pins = {"IN", "CU", "CD", "CLK"};
  for (auto child : ld_body.children())
  {
    int lid = child.attribute("localId").as_int(-1);
    if (lid < 0 || nodes.find(lid) == nodes.end())
      continue;

    if (nodes[lid].tag == "block" || nodes[lid].tag == "Block")
    {
      for (const auto &[formal, src] : nodes[lid].in_pins)
        if (enable_pins.count(formal) && nodes.count(src))
          nodes[src].feeds.push_back(lid);
      continue;
    }

    for (auto conn_node : child.select_nodes(".//connection"))
    {
      auto conn = conn_node.node();
      int src = conn.attribute("refLocalId").as_int(-1);
      if (src >= 0 && nodes.count(src))
        nodes[src].feeds.push_back(lid);
    }
  }

  // Step 4: invert the power-flow edges and mark which nodes the rails reach.
  //
  // Power flow is computed per node, not per rail-to-sink path:
  //
  //     pf(n) = (OR over predecessors p of pf(p)) AND cond(n)
  //
  // which needs each node's predecessors and costs O(V+E). Enumerating simple
  // paths instead — the distributed form of the same expression — is
  // exponential in the number of parallel branches, and reached 112s of
  // GOTO-creation time on a network of 36 contacts.
  //
  // Reachability is tracked separately because a node whose predecessors never
  // reach a rail has pf = false in every scan. That is indistinguishable from a
  // correctly de-energised node in the emitted IR, so such a sink is diagnosed
  // (below) rather than left to verify over strictly less behaviour.
  std::vector<int> left_rails;
  for (auto &[lid, g] : nodes)
    if (g.tag == "leftPowerRail")
      left_rails.push_back(lid);

  // `nodes` is unordered, so the predecessor order and the order of the blocks
  // no sink consumes would otherwise depend on hashing.
  const std::vector<int> by_document = ids_in_document_order(nodes);

  std::map<int, std::vector<int>> preds;
  for (int lid : by_document)
    for (int succ : nodes.at(lid).feeds)
      preds[succ].push_back(lid);

  std::set<int> rail_reaches;
  {
    std::vector<int> queue(left_rails.begin(), left_rails.end());
    for (int rail : left_rails)
      rail_reaches.insert(rail);
    while (!queue.empty())
    {
      const int cur = queue.back();
      queue.pop_back();
      for (int succ : nodes.at(cur).feeds)
        if (rail_reaches.insert(succ).second)
          queue.push_back(succ);
    }
  }

  // Predecessors that carry power: a node fed only by unreachable nodes is
  // dead, and the callers treat it as an undriven sink.
  auto live_preds = [&](int lid) {
    std::vector<int> live;
    auto it = preds.find(lid);
    if (it != preds.end())
      for (int p : it->second)
      {
        if (rail_reaches.count(p))
          live.push_back(p);
        else
          require_modeled_source(nodes.at(p));
      }
    return live;
  };

  // Step 5: rung construction helpers.
  int rung_counter = 0;
  int acc_counter = 0;
  const LdLocation loc{source_file, 0, 0};

  auto new_rung = [&]() {
    RungNode r;
    r.id = "g" + std::to_string(rung_counter++);
    r.loc = loc;
    return r;
  };

  auto make_contact =
    [&](const std::string &var, bool negated, ContactEdge edge) {
      RungElement e;
      e.loc = loc;
      e.kind = RungElementKind::Contact;
      e.contact.kind =
        negated ? ContactKind::NormallyClosed : ContactKind::NormallyOpen;
      e.contact.edge = edge;
      e.contact.variable = var;
      e.contact.loc = loc;
      return e;
    };

  auto make_coil = [&](const std::string &var, CoilKind kind) {
    RungElement e;
    e.loc = loc;
    e.kind = RungElementKind::Coil;
    e.coil.kind = kind;
    e.coil.variable = var;
    e.coil.loc = loc;
    return e;
  };

  std::set<std::string> declared_synth;
  auto synth_var =
    [&](const std::string &name, VarKind kind, bool driven, long long init) {
      if (!declared_synth.insert(name).second)
        return name;
      VarDecl v;
      v.name = name;
      v.kind = kind;
      // Pins written by an FB step must not be mistaken for physical inputs by
      // the I/O inference heuristic, which would havoc them every scan.
      v.is_output = driven;
      v.init_value = init;
      v.loc = loc;
      v.synthesized = true;
      synth_vars.push_back(v);
      return name;
    };

  auto inst_name = [&](int block_id) {
    const GNode &g = nodes.at(block_id);
    return g.instance_name.empty() ? "blk" + std::to_string(block_id)
                                   : g.instance_name;
  };

  auto pin_name = [&](int block_id, const char *pin) {
    return inst_name(block_id) + "__" + pin;
  };

  // Resolve a block data pin (PT, PV) to a variable name: the declared
  // variable it is wired to, or a synthesised constant holding its literal.
  auto resolve_data_pin =
    [&](int block_id, const char *pin, VarKind kind) -> std::string {
    const GNode &g = nodes.at(block_id);
    auto it = g.in_pins.find(pin);
    if (it == g.in_pins.end() || !nodes.count(it->second))
      return synth_var(pin_name(block_id, pin), kind, false, 0);

    const GNode &src = nodes.at(it->second);
    if (!src.var.empty())
      return src.var; // wired to a declared variable
    // A block output here would be read as the constant 0 (#7389).
    if (src.expression.empty())
      throw UnsupportedConstructError(
        g.instance_name + " pin " + pin + " driven by " + label(src), 2);

    long long value = 0;
    if (!literal_to_ticks(src.expression, interval_ms, value))
    {
      // An <inVariable> may hold a symbol rather than a literal; treat a bare
      // identifier as a variable reference.
      if (is_identifier(src.expression))
        return src.expression;
      throw UnsupportedConstructError(
        g.instance_name + " pin " + pin + " literal '" + src.expression + "'",
        2);
    }
    return synth_var(pin_name(block_id, pin), kind, false, value);
  };

  // The element a node contributes to a rung that reads its power flow: a
  // contact tests its own operand, a block hands on its Q pin, and a rail is
  // unconditionally live so it contributes nothing.
  std::function<void(int)> ensure_pf;

  // Name the power flow out of a node. Contacts get one variable per node
  // rather than per operand: the same operand may appear on several rungs with
  // different upstream conditions. A block's power flow is its Q pin, already
  // assigned by its own step.
  auto pf_name = [&](int lid) {
    const GNode &g = nodes.at(lid);
    if (g.tag == "block" || g.tag == "Block")
      return pin_name(lid, "Q");
    return "pf" + std::to_string(lid);
  };

  // The element a node contributes to a rung that reads its power flow.
  auto pf_contact = [&](int lid) {
    require_modeled_source(nodes.at(lid));
    return make_contact(pf_name(lid), false, ContactEdge::None);
  };

  // Emit the rungs that assign a node's power flow, once per node per sink
  // (step 7). The accumulator is cleared and then set from each live
  // predecessor: one clear plus one rung per edge.
  std::set<int> pf_emitted;
  std::set<int> pf_in_progress;
  auto emit_pf = [&](int lid) {
    const GNode &g = nodes.at(lid);
    const std::string acc = synth_var(pf_name(lid), VarKind::BOOL, true, 0);
    const auto live = live_preds(lid);

    RungNode clear = new_rung();
    clear.elements.push_back(make_coil(acc, CoilKind::Reset));
    net.rungs.push_back(std::move(clear));

    for (int p : live)
    {
      RungNode r = new_rung();
      // The rail is always live, so a node wired straight to it needs only its
      // own condition.
      if (nodes.at(p).tag != "leftPowerRail")
        r.elements.push_back(pf_contact(p));
      r.elements.push_back(make_contact(g.var, g.negated, g.edge));
      r.elements.push_back(make_coil(acc, CoilKind::Set));
      net.rungs.push_back(std::move(r));
    }
  };

  std::function<void(int)> emit_block;

  // Assign a node's power flow, after its predecessors'. Recursion depth is
  // bounded by the longest chain, and the in-progress set turns a cyclic
  // network into a diagnostic rather than a stack overflow.
  ensure_pf = [&](int lid) {
    const GNode &g = nodes.at(lid);
    if (g.tag == "leftPowerRail")
      return;
    if (pf_in_progress.count(lid))
      throw LdParseError(
        "graphical LD: power flow into localId " + std::to_string(lid) +
        " is cyclic");
    if (!pf_emitted.insert(lid).second)
      return;
    pf_in_progress.insert(lid);

    for (int p : live_preds(lid))
      ensure_pf(p);

    if (g.tag == "block" || g.tag == "Block")
      emit_block(lid);
    else if (g.tag == "contact")
      emit_pf(lid);
    else if (!is_coil_tag(g.tag))
      throw UnsupportedConstructError(
        g.tag + (g.var.empty() ? "" : " (var=" + g.var + ")"), 2);

    pf_in_progress.erase(lid);
  };

  // Drive a sink from the OR of its live predecessors' power flow. A single
  // predecessor needs no accumulator and drives the sink directly.
  auto emit_sink = [&](int sink_id, const std::string &target, CoilKind kind) {
    const auto live = live_preds(sink_id);
    // Nothing would ever assign the sink, so it would hold its initial value
    // for every scan and any property over it would pass vacuously. A block
    // driving the sink whose enable pin is not one of enable_pins (step 3)
    // gets no incoming edge and lands here, so report that block rather than
    // the sink itself.
    if (live.empty())
    {
      for (const auto &[lid, g] : nodes)
        if (
          g.tag == "block" &&
          std::find(g.feeds.begin(), g.feeds.end(), sink_id) != g.feeds.end())
          throw UnsupportedConstructError(g.type_name, 2);
      throw UnsupportedConstructError("undriven sink " + target, 2);
    }

    for (int p : live)
      ensure_pf(p);

    if (live.size() == 1 && nodes.at(live.front()).tag != "leftPowerRail")
    {
      RungNode r = new_rung();
      r.elements.push_back(pf_contact(live.front()));
      r.elements.push_back(make_coil(target, kind));
      net.rungs.push_back(std::move(r));
      return;
    }

    // One accumulator per sink: two sinks driving the same variable (a
    // set/reset coil pair, say) must not share one.
    const std::string acc = synth_var(
      target + "__pf" + std::to_string(acc_counter++), VarKind::BOOL, true, 0);

    RungNode clear = new_rung();
    clear.elements.push_back(make_coil(acc, CoilKind::Reset));
    net.rungs.push_back(std::move(clear));

    for (int p : live)
    {
      RungNode r = new_rung();
      if (nodes.at(p).tag != "leftPowerRail")
        r.elements.push_back(pf_contact(p));
      r.elements.push_back(make_coil(acc, CoilKind::Set));
      net.rungs.push_back(std::move(r));
    }

    RungNode drive = new_rung();
    drive.elements.push_back(make_contact(acc, false, ContactEdge::None));
    drive.elements.push_back(make_coil(target, kind));
    net.rungs.push_back(std::move(drive));
  };

  auto power_flow = [&](int lid) {
    ensure_pf(lid);
    return pf_name(lid);
  };

  // Emit a function block: first the rungs driving its enable pin, then the
  // FB step itself.  Blocks feeding this one are emitted first so that their
  // output pins are already assigned when this block reads them.
  std::set<int> emitted_blocks;
  emit_block = [&](int block_id) {
    if (!emitted_blocks.insert(block_id).second)
      return;

    const GNode &g = nodes.at(block_id);
    for (int p : live_preds(block_id))
      ensure_pf(p);

    FBKind kind;
    try
    {
      kind = fb_kind_of(g.type_name);
    }
    catch (const LdParseError &)
    {
      // User-defined FBs are executed from their Structured Text body
      // (UserFBInstance), not as a rung element.
      return;
    }

    // The pin power flow enters the block by, and the step it lowers to.
    const char *enable;
    RungElementKind step_kind;
    switch (kind)
    {
    case FBKind::TON:
    case FBKind::TOF:
    case FBKind::TP:
      enable = "IN";
      step_kind = RungElementKind::TimerFB;
      break;
    case FBKind::CTU:
      enable = "CU";
      step_kind = RungElementKind::CounterFB;
      break;
    case FBKind::CTD:
      enable = "CD";
      step_kind = RungElementKind::CounterFB;
      break;
    case FBKind::R_TRIG:
    case FBKind::F_TRIG:
      enable = "CLK";
      step_kind = RungElementKind::EdgeFB;
      break;
    default:
      return;
    }

    const std::string enable_var =
      synth_var(pin_name(block_id, enable), VarKind::BOOL, true, 0);
    emit_sink(block_id, enable_var, CoilKind::Output);

    RungElement e;
    e.loc = loc;
    e.kind = step_kind;
    switch (step_kind)
    {
    case RungElementKind::TimerFB:
      e.timer_fb.kind = kind;
      e.timer_fb.instance_name = inst_name(block_id);
      e.timer_fb.IN_var = enable_var;
      e.timer_fb.PT_var = resolve_data_pin(block_id, "PT", VarKind::TIME);
      e.timer_fb.Q_var =
        synth_var(pin_name(block_id, "Q"), VarKind::BOOL, true, 0);
      e.timer_fb.ET_var =
        synth_var(pin_name(block_id, "ET"), VarKind::TIME, true, 0);
      e.timer_fb.loc = loc;
      break;

    case RungElementKind::EdgeFB:
      e.edge_fb.kind = kind;
      e.edge_fb.instance_name = inst_name(block_id);
      e.edge_fb.CLK_var = enable_var;
      e.edge_fb.Q_var =
        synth_var(pin_name(block_id, "Q"), VarKind::BOOL, true, 0);
      e.edge_fb.loc = loc;
      break;

    default: // CounterFB
      e.counter_fb.kind = kind;
      e.counter_fb.instance_name = inst_name(block_id);
      if (kind == FBKind::CTU)
      {
        e.counter_fb.CU_var = enable_var;
        e.counter_fb.R_var = control_pin(
          nodes, rail_reaches, g, inst_name(block_id), {"R"}, power_flow);
      }
      else
      {
        e.counter_fb.CD_var = enable_var;
        // IEC 61131-3 names the CTD load pin LD; CODESYS names it LOAD.
        e.counter_fb.LD_var = control_pin(
          nodes,
          rail_reaches,
          g,
          inst_name(block_id),
          {"LD", "LOAD"},
          power_flow);
      }
      e.counter_fb.PV_var = resolve_data_pin(block_id, "PV", VarKind::INT);
      e.counter_fb.Q_var =
        synth_var(pin_name(block_id, "Q"), VarKind::BOOL, true, 0);
      e.counter_fb.CV_var =
        synth_var(pin_name(block_id, "CV"), VarKind::INT, true, 0);
      e.counter_fb.loc = loc;
      break;
    }

    RungNode step = new_rung();
    step.elements.push_back(e);
    net.rungs.push_back(std::move(step));
  };

  // Step 6: order the coils as Beremiz does (PLCGenerator.SortInstances): by
  // row, where coils less than 10 apart vertically share a row, then by x. The
  // rightPowerRail's connection list plays no part in it. That comparison is
  // not transitive, so it sorts stably from document order, as Beremiz does;
  // `nodes` is unordered, and iterating it made the order depend on hashing
  // (#7352).
  std::vector<int> coils;
  for (auto &[lid, g] : nodes)
    if (is_coil_tag(g.tag))
      coils.push_back(lid);
  std::sort(coils.begin(), coils.end(), [&](int a, int b) {
    return nodes.at(a).document_order < nodes.at(b).document_order;
  });
  const auto coil_before = [&](int a, int b) {
    const GNode &ga = nodes.at(a), &gb = nodes.at(b);
    return std::abs(ga.y - gb.y) < 10 ? ga.x < gb.x : ga.y < gb.y;
  };
  require_total_order(coils, coil_before);
  std::stable_sort(coils.begin(), coils.end(), coil_before);

  // Step 7: emit the coils. Evaluation is sequential, as in the ST Beremiz
  // generates for MATIEC: each coil re-reads its contacts after every earlier
  // write, including one made by an earlier coil of the same rung (#7352), so
  // no power flow is reused across coils. A block still runs once per scan.
  for (int coil : coils)
  {
    const GNode &g = nodes.at(coil);
    require_plain_coil(g.negated, g.edge, g.var);
    pf_emitted.clear();
    CoilKind kind = CoilKind::Output;
    if (g.storage == "set")
      kind = CoilKind::Set;
    else if (g.storage == "reset")
      kind = CoilKind::Reset;
    emit_sink(coil, g.var, kind);
  }

  // Blocks whose outputs drive nothing still advance their internal state
  // every scan, so they are emitted even when no coil consumes them, after
  // every coil and reading the values the coils left, as Beremiz orders them.
  pf_emitted.clear();
  for (int lid : by_document)
    if (nodes.at(lid).tag == "block" || nodes.at(lid).tag == "Block")
      emit_block(lid);

  return true;
}

NetworkNode PlcopenXmlParser::parse_network(const void *node_ptr)
{
  const auto &n = *static_cast<const pugi::xml_node *>(node_ptr);
  NetworkNode net;
  net.name = text_or_attr(n, "name", "name");
  net.loc = loc_from_node(n, source_file_);

  for (auto rung : n.children("rung"))
    net.rungs.push_back(parse_rung(&rung));
  for (auto rung : n.children("Rung"))
    net.rungs.push_back(parse_rung(&rung));

  // Graphical LD (tc6_0201): if no textual <rung> children were found,
  // attempt to extract rung logic from the connection graph.
  if (net.rungs.empty())
    parse_graphical_ld(n, net, source_file_, synth_vars_, scan_interval_ms_);

  return net;
}

// -----------------------------------------------------------------------
// Schema normalisation
// -----------------------------------------------------------------------

// Replace TIA Portal / Rockwell element names with canonical PLCopen names.
static void rename_vendor_tags(pugi::xml_node node)
{
  // Rockwell uses "contactNO" / "contactNC"; normalise to "contact" with
  // negated attr.
  for (auto child : node.children())
  {
    std::string tag = child.name();
    if (tag == "contactNO")
      child.set_name("contact");
    else if (tag == "contactNC")
    {
      child.set_name("contact");
      child.append_attribute("negated").set_value("negated");
    }
    rename_vendor_tags(child);
  }
}

struct pugi_doc_wrapper
{
  pugi::xml_document doc;
};

void PlcopenXmlParser::normalise(pugi_doc_wrapper &w)
{
  rename_vendor_tags(w.doc.root());
}

// -----------------------------------------------------------------------
// Program variables written by a wire
// -----------------------------------------------------------------------

// An <outVariable> means "<var> := <source>". The only source translated is
// the output pin of a user FB instance in the same body; localIds are unique
// per body only.
static std::string wired_variable(const pugi::xml_node &ov)
{
  const std::string var = ov.child("expression").child_value();
  return var.empty() ? ov.child("variable").child_value() : var;
}

static const UserFBDef *fb_output_source(
  const pugi::xml_node &ov,
  const pugi::xml_node &src,
  const LdAst &ast)
{
  const std::string pin = ov.select_node(".//connection")
                            .node()
                            .attribute("formalParameter")
                            .as_string();
  const std::string type = src.attribute("typeName").as_string();
  if (
    std::string(ov.name()) != "outVariable" || wired_variable(ov).empty() ||
    std::string(src.name()) != "block")
    return nullptr;
  // In/out pins sit in input_vars and may be read after the call.
  auto has_pin = [&pin](const std::vector<FBVarDecl> &vars) {
    return std::any_of(vars.begin(), vars.end(), [&](const FBVarDecl &v) {
      return v.name == pin;
    });
  };
  for (const auto &def : ast.user_fb_defs)
    if (
      def.type_name == type &&
      (has_pin(def.output_vars) || has_pin(def.input_vars)))
      return &def;
  return nullptr;
}

static std::vector<FBOutWire>
out_wires_of(const pugi::xml_node &blk, const LdAst &ast)
{
  std::vector<FBOutWire> wires;
  const std::string id = blk.attribute("localId").as_string();
  for (auto ov : blk.parent().children("outVariable"))
  {
    const pugi::xml_node conn = ov.select_node(".//connection").node();
    if (
      conn.attribute("refLocalId").as_string() == id &&
      fb_output_source(ov, blk, ast))
      wires.push_back(
        {wired_variable(ov), conn.attribute("formalParameter").as_string()});
  }
  return wires;
}

// Any other source, an operator block, a timer or counter pin, or another
// variable, would leave <var> unassigned and every property over it vacuous
// (#7389), so it is refused.
static void
reject_unmodelled_wires(const pugi::xml_node &root, const LdAst &ast)
{
  for (auto xp : root.select_nodes(
         "//pou[@pouType='program']//*[self::LD or self::ladderDiagram]"
         "//*[self::outVariable or self::inOutVariable]"))
  {
    const pugi::xml_node ov = xp.node();
    const pugi::xml_node conn = ov.select_node(".//connection").node();
    if (!conn)
      continue;
    const std::string ref = conn.attribute("refLocalId").as_string();
    const std::string pin = conn.attribute("formalParameter").as_string();
    const pugi::xml_node src =
      ov.parent().find_child_by_attribute("localId", ref.c_str());
    if (fb_output_source(ov, src, ast))
      continue;
    const std::string type = src.attribute("typeName").as_string();
    const std::string what = !src           ? "localId " + ref
                             : type.empty() ? std::string(src.name())
                                            : type;
    throw UnsupportedConstructError(
      std::string(ov.name()) + " " + wired_variable(ov) + " driven by " + what +
        (pin.empty() ? "" : " output " + pin),
      2);
  }
}

// -----------------------------------------------------------------------
// Untranslated POU bodies
// -----------------------------------------------------------------------

// A body the front end does not translate leaves the scan cycle empty, so every
// property holds vacuously and the run reports a proof (#7354). Accept by
// whitelist, so a notation added to the schema later fails closed.
//
// Both the location and the notation have to match what parse() collects
// above: <addData> and <documentation> nest an unrelated <body> under the POU,
// and a ladder body under <transitions> is collected by nobody.
static void
reject_untranslated_bodies(const pugi::xml_node &root, const LdAst &ast)
{
  for (auto xpath_node : root.select_nodes(
         "//pou/body/* | //pou/actions/action/body/* | "
         "//pou/transitions/transition/body/*"))
  {
    const pugi::xml_node lang = xpath_node.node();
    const std::string tag = lang.name();

    const pugi::xml_node holder = lang.parent().parent();
    const std::string where = holder.name();
    const pugi::xml_node pou =
      where == "pou" ? holder : holder.parent().parent();
    const std::string pou_name = pou.attribute("name").as_string();
    const std::string pou_type = pou.attribute("pouType").as_string();

    // Only a program's LD body is translated: a function block's or a
    // function's would run once per scan in the program's scope, not per
    // instance or call in its own (#7581).
    if (
      (tag == "LD" || tag == "ladderDiagram") &&
      (where == "pou" || where == "action") && pou_type == "program")
      continue;

    // st_fb_translator inlines a function block's Structured Text body into
    // the scan cycle, but only once the definition has registered: an FB with
    // no output pin or an empty body is dropped, and dropping it silently is
    // the same defect as dropping the body outright.
    const bool translated_fb_body =
      tag == "ST" && pou_type == "functionBlock" &&
      std::any_of(
        ast.user_fb_defs.begin(),
        ast.user_fb_defs.end(),
        [&pou_name](const UserFBDef &d) { return d.type_name == pou_name; });
    if (translated_fb_body)
      continue;

    const std::string site =
      where == "pou" ? "POU '" + pou_name + "'"
                     : where + " '" + holder.attribute("name").as_string() +
                         "' of POU '" + pou_name + "'";
    throw UnsupportedConstructError(tag + " body of " + site, 2);
  }
}

// -----------------------------------------------------------------------
// Top-level parse()
// -----------------------------------------------------------------------

static bool shared_section(const pugi::xml_node &vars)
{
  const std::string tag = vars.name();
  return tag == "inOutVars" || tag == "externalVars";
}

// The model has one scan loop running every program body once, in document
// order: several tasks, program instances, or programs (#7581) would need a
// schedule and separate scopes.
static void reject_concurrent_programs(const pugi::xml_node &root)
{
  if (root.select_nodes("//task").size() > 1)
    throw UnsupportedConstructError("more than one task", 2);
  if (root.select_nodes("//pouInstance").size() > 1)
    throw UnsupportedConstructError("more than one program instance", 2);
  if (root.select_nodes("//pou[@pouType='program']").size() > 1)
    throw UnsupportedConstructError("more than one program POU", 2);
}

struct VariableUses
{
  std::set<std::string> contact, coil, block_out, pin_in;
};

static VariableUses collect_uses(const LdAst &ast)
{
  VariableUses u;
  for (const auto &net : ast.networks)
    for (const auto &rung : net.rungs)
      for (const auto &elem : rung.elements)
        switch (elem.kind)
        {
        case RungElementKind::Contact:
          u.contact.insert(elem.contact.variable);
          break;
        case RungElementKind::Coil:
          u.coil.insert(elem.coil.variable);
          break;
        case RungElementKind::TimerFB:
          u.block_out.insert({elem.timer_fb.Q_var, elem.timer_fb.ET_var});
          u.pin_in.insert(elem.timer_fb.IN_var);
          break;
        case RungElementKind::CounterFB:
          u.block_out.insert({elem.counter_fb.Q_var, elem.counter_fb.CV_var});
          u.pin_in.insert(
            {elem.counter_fb.CU_var,
             elem.counter_fb.CD_var,
             elem.counter_fb.R_var,
             elem.counter_fb.LD_var});
          break;
        case RungElementKind::EdgeFB:
          u.block_out.insert(elem.edge_fb.Q_var);
          u.pin_in.insert(elem.edge_fb.CLK_var);
          break;
        case RungElementKind::ArithFB:
          u.block_out.insert(elem.arith_fb.OUT_var);
          break;
        }
  for (const auto &fb : ast.user_fb_instances)
    for (const auto &wire : fb.out_wires)
      u.block_out.insert(wire.prog_var);
  return u;
}

// Heuristic I/O inference for programs whose variables have neither a hardware
// address nor an interface direction (tutorial and simulation programs that
// declare everything in <localVars>). A variable that appears only as a contact
// is an input and one that appears only as a coil is an output. A variable that
// a timer, counter, arithmetic block or user function block writes is driven by
// the program, so reading it through a contact does not make it an input.
static void infer_io_directions(LdAst &ast)
{
  const VariableUses u = collect_uses(ast);
  for (auto &v : ast.variables)
  {
    if (v.is_input || v.is_output)
      continue;
    const bool read = u.contact.count(v.name);
    const bool coiled = u.coil.count(v.name);
    const bool pin_read = !v.synthesized && u.pin_in.count(v.name);
    if ((read || pin_read) && !coiled && !u.block_out.count(v.name))
      v.is_input = true;
    else if (coiled && !read)
      v.is_output = true;
  }
}

static void reject_derived_operands(const LdAst &ast)
{
  const VariableUses u = collect_uses(ast);
  for (const auto &v : ast.variables)
    if (
      !v.derived_type.empty() &&
      (u.contact.count(v.name) || u.coil.count(v.name) ||
       u.pin_in.count(v.name)))
      throw UnsupportedConstructError(
        "variable " + v.name + " of type " + v.derived_type +
          " used as a Boolean operand",
        2);
}

// The shadow of a timer or counter is named after its instance, or after its Q
// variable when it has none; two blocks must not share one.
static void reject_shared_shadow_keys(const LdAst &ast)
{
  std::set<std::string> timers, counters, edges;
  for (const auto &net : ast.networks)
    for (const auto &rung : net.rungs)
      for (const auto &elem : rung.elements)
      {
        std::set<std::string> *seen = nullptr;
        std::string key;
        if (elem.kind == RungElementKind::TimerFB)
        {
          seen = &timers;
          key = elem.timer_fb.instance_name.empty()
                  ? elem.timer_fb.Q_var
                  : elem.timer_fb.instance_name;
        }
        else if (elem.kind == RungElementKind::CounterFB)
        {
          seen = &counters;
          key = elem.counter_fb.instance_name.empty()
                  ? elem.counter_fb.Q_var
                  : elem.counter_fb.instance_name;
        }
        else if (elem.kind == RungElementKind::EdgeFB)
        {
          seen = &edges;
          key = elem.edge_fb.instance_name.empty() ? elem.edge_fb.Q_var
                                                   : elem.edge_fb.instance_name;
        }
        if (seen && !seen->insert(key).second)
          throw UnsupportedConstructError(
            "two blocks (key " + key + ") share one previous-input shadow", 2);
      }
}

static bool plain_pin(const pugi::xml_node &v)
{
  const std::string neg = v.attribute("negated").as_string();
  const std::string edge = v.attribute("edge").as_string();
  return (neg.empty() || neg == "false" || neg == "0") &&
         (edge.empty() || edge == "none");
}

static void
check_textual_enable_pins(const pugi::xml_node &blk, const std::string &what)
{
  for (auto v : blk.children("variable"))
  {
    const std::string pin = v.attribute("formalParameter").as_string();
    const std::string text = trim(v.child_value());
    if (
      (pin == "EN" && ((!text.empty() && text != "TRUE") || !plain_pin(v))) ||
      (pin == "ENO" && !text.empty()))
      throw UnsupportedConstructError("wired " + pin + " on block " + what, 2);
  }
}

static void
check_graphical_en(const pugi::xml_node &blk, const std::string &what)
{
  for (auto v : blk.child("inputVariables").children("variable"))
  {
    if (std::string(v.attribute("formalParameter").as_string()) != "EN")
      continue;
    bool wired = !plain_pin(v);
    for (auto c : v.select_nodes(".//connection"))
    {
      auto src = blk.parent().find_child_by_attribute(
        "localId", c.node().attribute("refLocalId").as_string("-"));
      wired |= std::string(src.name()) != "leftPowerRail";
    }
    if (wired)
      throw UnsupportedConstructError("wired EN on block " + what, 2);
  }
}

static void
check_eno_consumers(const pugi::xml_node &blk, const std::string &what)
{
  const std::string id = blk.attribute("localId").as_string("-");
  for (auto c :
       blk.parent().select_nodes(".//connection[@formalParameter='ENO']"))
    if (
      std::string(c.node().attribute("refLocalId").as_string()) == id &&
      std::string(c.node().parent().parent().name()) != "rightPowerRail")
      throw UnsupportedConstructError("wired ENO on block " + what, 2);
}

// EN and ENO of a standard or user function block are not modeled. An EN
// wired to the left power rail (always true) is accepted; any other EN is
// refused, and so is an ENO that feeds anything but the right power rail.
static void reject_wired_enable_pins(const pugi::xml_node &root)
{
  std::set<std::string> user_fbs;
  for (auto pou : root.select_nodes("//pou[@pouType='functionBlock']"))
    user_fbs.insert(pou.node().attribute("name").as_string());

  for (auto sel : root.select_nodes(
         "//pou[@pouType='program']//block | //pou[@pouType='program']//Block"))
  {
    const pugi::xml_node blk = sel.node();
    const std::string type = blk.attribute("typeName").as_string();
    if (!fb_kind_of_std(type) && !user_fbs.count(type))
      continue;
    const std::string what =
      type + " (" + blk.attribute("instanceName").as_string() + ")";
    check_textual_enable_pins(blk, what);
    check_graphical_en(blk, what);
    check_eno_consumers(blk, what);
  }
}

static void check_declaration(std::set<std::string> &seen, const VarDecl &v)
{
  for (const char *prefix :
       {"__edge_prev_",
        "__edge_q_",
        "__timer_prev_",
        "__ctr_prev_",
        "__trig_m_"})
    if (v.name.rfind(prefix, 0) == 0)
      throw LdParseError(
        "variable " + v.name + " uses the reserved prefix " + prefix);
  if (!seen.insert(v.name).second)
    throw LdParseError("variable " + v.name + " is declared more than once");
}

LdAst PlcopenXmlParser::parse(const std::string &path)
{
  source_file_ = path;

  pugi_doc_wrapper w;
  pugi::xml_parse_result result = w.doc.load_file(path.c_str());
  if (!result)
    throw LdParseError(path + ": " + result.description());

  normalise(w);

  LdAst ast;
  ast.source_file = path;

  pugi::xml_node root = w.doc.document_element();

  // Detect interrupt tasks (Tier-2 rejection).
  // PLCopen XML interrupt tasks carry type="INTERRUPT" or taskType="INTERRUPT".
  // Periodic tasks have a priority attribute but type="CYCLIC" or no type.
  for (auto xpath :
       root.select_nodes("//task[@type='INTERRUPT' or @taskType='INTERRUPT']"))
  {
    (void)xpath;
    ast.has_interrupt_tasks = true;
    break;
  }

  if (ast.has_interrupt_tasks)
    throw UnsupportedConstructError("InterruptTask", 2);
  reject_concurrent_programs(root);

  // The cyclic task period sets the tick length of the fixed-tick time model
  // (§3.3): one scan iteration advances time by exactly one interval.
  scan_interval_ms_ = 0;
  for (auto xpath : root.select_nodes("//task[@interval]"))
  {
    const long long ms =
      task_interval_ms(xpath.node().attribute("interval").as_string(""));
    if (ms > 0)
    {
      scan_interval_ms_ = static_cast<unsigned>(ms);
      break;
    }
  }

  std::set<std::string> declared_names;
  // Program variables. A function block's interface is its own: each
  // instance gets it from the definition, under the instance's prefix (#7581).
  for (auto xpath_var : root.select_nodes(
         "//pou[@pouType='program']/interface/*[self::inputVars or "
         "self::outputVars or self::inOutVars or self::localVars or "
         "self::globalVars or self::externalVars]"))
  {
    pugi::xml_node vars_node = xpath_var.node();
    std::string vars_tag = vars_node.name();
    const bool input = vars_tag == "inputVars";
    const bool shared = shared_section(vars_node);
    for (auto var_node : vars_node.children("variable"))
    {
      VarDecl v = parse_var_decl(&var_node);
      check_declaration(declared_names, v);
      v.is_input |= input;
      v.shared |= shared;
      if (vars_tag.find("output") != std::string::npos)
        v.is_output = true;
      ast.variables.push_back(std::move(v));
    }
  }

  // Parse networks (one per POU body, plus one per SFC/transition action
  // body). Beremiz and other vendor tools commonly place the rung-bearing
  // <LD> network inside <pou><actions><action><body><LD>, not directly
  // under <pou><body>, when the LD logic is invoked from an SFC step
  // action rather than forming the POU's own top-level body. Both
  // locations must be searched, or the action-nested rungs are silently
  // skipped and the program verifies vacuously (no rung assignments,
  // all variables at their zero-initialised default).
  for (auto xpath_node : root.select_nodes(
         "//pou[@pouType='program']/body/LD | "
         "//pou[@pouType='program']/actions/action/body/LD"))
  {
    pugi::xml_node body_node = xpath_node.node();
    NetworkNode net = parse_network(&body_node);
    if (net.name.empty())
    {
      pugi::xml_node action_node = body_node.parent().parent();
      std::string action_name = (std::string)action_node.name() == "action"
                                  ? text_or_attr(action_node, "name", "name")
                                  : "";
      net.name = action_name.empty() ? "main" : action_name;
    }
    ast.networks.push_back(std::move(net));
  }
  for (auto xpath_node : root.select_nodes(
         "//pou[@pouType='program']/body/ladderDiagram | "
         "//pou[@pouType='program']/actions/action/body/ladderDiagram"))
  {
    pugi::xml_node body_node = xpath_node.node();
    NetworkNode net = parse_network(&body_node);
    if (net.name.empty())
    {
      pugi::xml_node action_node = body_node.parent().parent();
      std::string action_name = (std::string)action_node.name() == "action"
                                  ? text_or_attr(action_node, "name", "name")
                                  : "";
      net.name = action_name.empty() ? "main" : action_name;
    }
    ast.networks.push_back(std::move(net));
  }

  // Declare the pins and path accumulators the graphical resolver invented.
  // They are already marked as driven, so the inference below leaves them
  // alone rather than havocking them as physical inputs.
  append_synthesized(ast.variables, synth_vars_);

  // -------------------------------------------------------------------
  // User-defined function-block bodies (e.g. EQ_0/GT_0/SUB_0 wrappers that
  // may carry Ladder Logic Bombs).  Register each functionBlock POU's
  // Structured Text body, and record every block instance referencing one so
  // the converter can execute the translated body in the scan cycle.  This
  // makes logic hidden inside FB bodies reachable to the verifier instead of
  // being dropped as an unsupported rung element.
  // -------------------------------------------------------------------
  std::function<void(const pugi::xml_node &, std::string &)> collect_text =
    [&](const pugi::xml_node &n, std::string &out) {
      for (pugi::xml_node c : n)
      {
        if (c.type() == pugi::node_pcdata || c.type() == pugi::node_cdata)
          out += c.value();
        else
          collect_text(c, out);
      }
    };

  for (auto xp : root.select_nodes("//pou[@pouType='functionBlock']"))
  {
    pugi::xml_node pou = xp.node();
    UserFBDef def;
    def.type_name = pou.attribute("name").as_string();
    if (def.type_name.empty())
      continue;
    // Resolve a <variable>'s declared type the same way parse_var_decl does:
    // <type> holds a single child whose tag is the type name (or "derived"
    // carrying a name attribute).  Mapping through var_kind_from_string (which
    // knows REAL) keeps REAL FB variables from collapsing to BOOL/INT.
    auto fb_var_kind = [this](const pugi::xml_node &v) -> VarKind {
      pugi::xml_node tnode = v.child("type");
      pugi::xml_node first = tnode.first_child();
      if (!first)
        return VarKind::DINT; // numeric default for an untyped FB variable
      std::string tag = first.name();
      std::string type_str =
        (tag == "derived") ? first.attribute("name").as_string() : tag;
      return var_kind_from_string(type_str, tag == "derived");
    };
    auto collect = [&](const std::string &section) {
      std::vector<FBVarDecl> out;
      for (auto v :
           pou.select_nodes((".//interface/" + section + "/variable").c_str()))
        out.push_back(
          {v.node().attribute("name").as_string(), fb_var_kind(v.node())});
      return out;
    };
    // An in/out variable is typed like an input, a temporary like a local.
    def.input_vars = collect("inputVars");
    const auto in_out = collect("inOutVars");
    def.input_vars.insert(def.input_vars.end(), in_out.begin(), in_out.end());
    def.local_vars = collect("localVars");
    const auto temps = collect("tempVars");
    def.local_vars.insert(def.local_vars.end(), temps.begin(), temps.end());
    def.output_vars = collect("outputVars");
    pugi::xml_node st = pou.select_node(".//body/ST").node();
    if (!st)
      continue; // non-ST body (e.g. graphical FB) — not handled here
    collect_text(st, def.st_body);
    if (def.output_vars.empty() || def.st_body.empty())
      continue;
    ast.user_fb_defs.push_back(std::move(def));
  }

  if (!ast.user_fb_defs.empty())
  {
    for (auto xp : root.select_nodes("//pou[@pouType='program']//block"))
    {
      pugi::xml_node blk = xp.node();
      std::string tn = blk.attribute("typeName").as_string();
      for (const auto &def : ast.user_fb_defs)
      {
        if (def.type_name != tn)
          continue;
        UserFBInstance inst;
        inst.type_name = tn;
        inst.instance_name = blk.attribute("instanceName").as_string();
        inst.block_id = blk.attribute("localId").as_string();
        inst.in_wires = input_wires(blk);
        inst.out_wires = out_wires_of(blk, ast);
        inst.loc = {source_file_, 0, 0};
        ast.user_fb_instances.push_back(std::move(inst));
        break;
      }
    }
  }

  reject_wired_enable_pins(root);
  reject_shared_shadow_keys(ast);
  reject_derived_operands(ast);
  infer_io_directions(ast);

  // Last, so the function-block definitions above are already registered.
  reject_untranslated_bodies(root, ast);
  reject_unmodelled_wires(root, ast);

  return ast;
}
