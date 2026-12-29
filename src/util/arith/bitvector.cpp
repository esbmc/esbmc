#include <cstdlib>
#include <util/arith/bitvector.h>

unsigned bv_width(const typet &type)
{
  return atoi(type.width().c_str());
}

bool is_narrower_integer(const typet &type, const typet &other)
{
  const auto is_integer = [](const typet &t) {
    return t.is_signedbv() || t.is_unsignedbv();
  };
  return is_integer(type) && is_integer(other) &&
         bv_width(type) < bv_width(other);
}
