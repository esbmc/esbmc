#include <cassert>
#include <string>

int main()
{
  const std::string s("abc");
  const std::string t("xbc");
  // The count is min(n, size() - pos).
  assert(s.compare(1, std::string::npos, "bc") == 0);
  assert(s.compare(1, 10, "bd") < 0);
  assert(s.compare(1, std::string::npos, std::string("bc")) == 0);
  assert(s.compare(1, std::string::npos, t, 1, std::string::npos) == 0);
  assert(s.compare(1, 2, t, 1) == 0);
  assert(s.compare(3, 1, "") == 0);
  assert(s.compare(3, 1, t, 3, 1) == 0);
  assert(s.compare(0, 1, t, 0, 0) > 0);
  assert(s.compare(0, 0, t, 0, 1) < 0);
}
