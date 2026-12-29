#include <cassert>
#include <iomanip>
#include <sstream>
#include <string>

int main()
{
  std::ostringstream a;
  a << std::fixed << std::setprecision(1) << 9.96;
  assert(a.str() == "9.9");
}
