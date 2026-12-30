#include <bitset>
#include <cassert>
#include <string>

unsigned nondet_uint();

int main()
{
  unsigned x = nondet_uint();
  const std::bitset<4> b(x);
  assert(b.to_string() != "0101");
  return 0;
}
