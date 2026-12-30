#include <cassert>
#include <iomanip>
#include <sstream>
#include <string>

int main()
{
  std::ostringstream a;
  a << 0.123456789 << ' ' << 1000000.0 << ' ' << 0.00001;
  assert(a.str() == "0.123457 1e+06 1e-05");

  std::ostringstream b;
  b << std::fixed << std::setprecision(2) << 3.14159 << ' ' << 2.0;
  assert(b.str() == "3.14 2.00");

  // A tie goes to the even digit, and 0.015 is just below one.
  std::ostringstream c;
  c << std::fixed << std::setprecision(2) << 0.125 << ' ' << 0.015;
  assert(c.str() == "0.12 0.01");

  std::ostringstream d;
  d << std::scientific << std::setprecision(1) << 1250.0;
  assert(d.str() == "1.2e+03");
}
