#include <rust-frontend/rust_mir_file.h>

#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace
{
constexpr std::string_view magic = "ESBMCMIR";

// Every number is a little-endian uint64_t and every sequence follows its
// length. Each structured binding names every field of its struct, so one that
// is not read does not compile.
class readert
{
public:
  readert(std::string_view input, std::vector<std::shared_ptr<void>> &storage)
    : rest(input), arrays(storage)
  {
  }

  void decode(rust_mirt &value)
  {
    if (take(magic.size()) != magic)
      malformed();
    auto &[functions, types, is_unsafe] = value;
    fields(functions, types, is_unsafe);
    if (!rest.empty())
      malformed();
  }

private:
  std::string_view rest;
  std::vector<std::shared_ptr<void>> &arrays;

  [[noreturn]] static void malformed()
  {
    throw std::runtime_error("malformed output of the Rust driver");
  }

  std::string_view take(size_t count)
  {
    if (count > rest.size())
      malformed();
    const std::string_view result = rest.substr(0, count);
    rest.remove_prefix(count);
    return result;
  }

  template <typename T>
  void decode(T &value)
  {
    uint64_t number;
    std::memcpy(&number, take(sizeof(number)).data(), sizeof(number));
    value = static_cast<T>(number);
    if (static_cast<uint64_t>(value) != number)
      malformed();
  }

  void decode(rust_textt &value)
  {
    decode(value.size);
    value.data = take(value.size).data();
  }

  template <typename T>
  void decode(rust_slicet<T> &value)
  {
    decode(value.size);
    // Each element takes at least one number.
    if (value.size > rest.size() / sizeof(uint64_t))
      malformed();
    auto elements = std::make_shared<std::vector<T>>(value.size);
    for (T &element : *elements)
      decode(element);
    value.data = elements->data();
    arrays.push_back(std::move(elements));
  }

  template <typename... T>
  void fields(T &...values)
  {
    (decode(values), ...);
  }

  void decode(rust_validityt &value)
  {
    auto &[kind, start, start_high, end, end_high] = value;
    fields(kind, start, start_high, end, end_high);
  }

  void decode(rust_type_infot &value)
  {
    auto
      &[kind,
        pointee,
        name,
        members,
        member_names,
        length,
        discriminants,
        offsets,
        align,
        untagged,
        niche_values,
        absent,
        uninhabited,
        niche_path,
        validity,
        size,
        is_bucket] = value;
    fields(
      kind,
      pointee,
      name,
      members,
      member_names,
      length,
      discriminants,
      offsets,
      align,
      untagged,
      niche_values,
      absent,
      uninhabited,
      niche_path,
      validity,
      size,
      is_bucket);
  }

  void decode(rust_projectiont &value)
  {
    auto &[kind, number, to, type] = value;
    fields(kind, number, to, type);
  }

  void decode(rust_operandt &value)
  {
    auto &[type, is_local, number, projection, high] = value;
    fields(type, is_local, number, projection, high);
  }

  void decode(rust_localt &value)
  {
    auto &[type, name, is_static, read_only] = value;
    fields(type, name, is_static, read_only);
  }

  void decode(rust_statementt &value)
  {
    auto &[op, line, dst, overflow, lhs, rhs, operands, variant] = value;
    fields(op, line, dst, overflow, lhs, rhs, operands, variant);
  }

  void decode(rust_switch_targett &value)
  {
    auto &[number, target, high] = value;
    fields(number, target, high);
  }

  void decode(rust_terminatort &value)
  {
    auto
      &[op,
        line,
        dst,
        target,
        otherwise,
        expected,
        arg,
        message,
        targets,
        args,
        callee] = value;
    fields(
      op,
      line,
      dst,
      target,
      otherwise,
      expected,
      arg,
      message,
      targets,
      args,
      callee);
  }

  void decode(rust_blockt &value)
  {
    auto &[statements, terminator] = value;
    fields(statements, terminator);
  }

  void decode(rust_functiont &value)
  {
    auto &[name, arg_count, locals, blocks, frozen] = value;
    fields(name, arg_count, locals, blocks, frozen);
  }
};
} // namespace

rust_mir_filet::rust_mir_filet(std::string contents)
  : mir(), bytes(std::move(contents))
{
  readert(bytes, arrays).decode(mir);
}
