#include <bitset>
#include <cassert>
#include <string>

unsigned nondet_uint();

int main()
{
  unsigned x = nondet_uint();
  const std::bitset<4> b(x);
  std::string s = b.to_string();
  assert(s.size() == 4);
  assert((s[0] == '1') == ((x & 8) != 0) && (s[3] == '1') == ((x & 1) != 0));
  assert(b.to_ullong() == (x & 15));
  assert(b.count() <= 4);
  assert(std::bitset<3>(5).to_string('.', '#') == "#.#");
  return 0;
}
