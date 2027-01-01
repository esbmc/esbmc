#include <util/expr/shared_subexpr.h>

#include <irep2/irep2_expr.h>

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
struct node_info
{
  size_t parents = 0;
  size_t tree_size = 1;
};

using info_mapt = std::unordered_map<const expr2t *, node_info>;

constexpr size_t tree_size_cap = size_t(1) << 40;

size_t count_nodes(const expr2tc &e, info_mapt &info)
{
  auto [it, fresh] = info.try_emplace(e.get());
  ++it->second.parents;
  if (!fresh)
    return it->second.tree_size;

  size_t size = 1;
  e->foreach_operand([&](const expr2tc &op) {
    if (!is_nil_expr(op))
      size = std::min(size + count_nodes(op, info), tree_size_cap);
  });
  info[e.get()].tree_size = size;
  return size;
}

class extractort
{
public:
  extractort(const info_mapt &info, size_t min_tree_size)
    : info(info), min_tree_size(min_tree_size)
  {
  }

  expr2tc rewrite(const expr2tc &e)
  {
    if (is_nil_expr(e))
      return e;
    if (auto it = done.find(e.get()); it != done.end())
      return it->second;

    expr2tc copy = e->clone();
    bool changed = false;
    copy->Foreach_operand([&](expr2tc &op) {
      expr2tc rewritten = rewrite(op);
      changed |= rewritten.get() != op.get();
      op = rewritten;
    });
    expr2tc result = changed ? copy : e;

    const node_info &n = info.at(e.get());
    if (n.parents > 1 && n.tree_size >= min_tree_size)
    {
      expr2tc name =
        symbol2tc(e->type, "$shared" + std::to_string(definitions.size()));
      definitions.emplace_back(name, result);
      result = name;
    }
    done.emplace(e.get(), result);
    return result;
  }

  std::vector<std::pair<expr2tc, expr2tc>> definitions;

private:
  const info_mapt &info;
  const size_t min_tree_size;
  std::unordered_map<const expr2t *, expr2tc> done;
};
} // namespace

std::string print_with_shared_subexprs(
  const expr2tc &e,
  const std::function<std::string(const expr2tc &)> &print,
  size_t min_tree_size)
{
  info_mapt info;
  count_nodes(e, info);
  extractort extractor(info, min_tree_size);
  const expr2tc root = extractor.rewrite(e);
  if (extractor.definitions.empty())
    return print(e);

  std::string text = print(root);
  for (const auto &[name, value] : extractor.definitions)
    text += "\n  where " + print(name) + " := " + print(value);
  return text;
}
