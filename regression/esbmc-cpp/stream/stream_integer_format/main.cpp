#include <cassert>
#include <iomanip>
#include <sstream>
#include <string>

int main()
{
  std::ostringstream a;
  a << std::showbase << std::hex << 255 << ' ' << std::oct << 8;
  assert(a.str() == "0xff 010");
  a << std::noshowbase << std::dec;

  std::ostringstream b;
  b << std::showpos << 3 << ' ' << 1.5 << std::noshowpos;
  assert(b.str() == "+3 +1.5");

  std::ostringstream c;
  c << std::internal << std::setfill('0') << std::setw(5) << -42;
  assert(c.str() == "-0042");
}
