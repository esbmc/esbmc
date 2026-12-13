#ifndef ESBMC_RUST_FFI_H
#define ESBMC_RUST_FFI_H

#include <cstddef>
#include <cstdint>

enum class rust_typet : uint32_t
{
  unit,
  boolean,
  u8,
  u16,
  u32,
  u64
};

enum class rust_opt : uint32_t
{
  use,
  cast,
  add,
  sub,
  eq,
  ne,
  lt,
  le,
  gt,
  ge,
  checked_add,
  checked_sub,
  goto_,
  switch_,
  return_,
  panic,
  assert_,
  nondet,
  assume
};

template <typename T>
struct rust_slicet
{
  const T *data;
  size_t size;
};

using rust_textt = rust_slicet<char>;

// A local operand uses value as an index; its type comes from the local table.
struct rust_operandt
{
  rust_typet type;
  uint32_t is_local;
  uint64_t value;
};

struct rust_localt
{
  rust_typet type;
  rust_textt name;
};

struct rust_statementt
{
  rust_opt op;
  size_t line;
  size_t dst;
  size_t overflow;
  rust_operandt lhs;
  rust_operandt rhs;
};

struct rust_switch_targett
{
  uint64_t value;
  size_t target;
};

struct rust_terminatort
{
  rust_opt op;
  size_t line;
  size_t dst;
  size_t target;
  size_t otherwise;
  uint32_t expected;
  rust_operandt arg;
  rust_textt message;
  rust_slicet<rust_switch_targett> targets;
};

struct rust_blockt
{
  rust_slicet<rust_statementt> statements;
  rust_terminatort terminator;
};

struct rust_mirt
{
  rust_slicet<rust_localt> locals;
  rust_slicet<rust_blockt> blocks;
};

// MIR storage is borrowed only for the duration of the callback.
using rust_mir_callbackt = void (*)(void *, const rust_mirt *) noexcept;
extern "C" int esbmc_rust_compile(
  const char *source,
  const char *runtime,
  rust_mir_callbackt callback,
  void *user) noexcept;

#endif
