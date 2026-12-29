#include <cassert>
#include <string>

int main()
{
  const std::string t("a\0cd", 4);
  std::string a = t.substr(0, 3);
  assert(a.size() == 3);
  assert(a[1] == '\0');
  assert(a[2] == 'c');
  assert(t.substr(1).size() == 3);
  assert(t.substr(1, std::string::npos)[2] == 'd');

  std::string b(t, 1, 2);
  assert(b.size() == 2);
  assert(b[1] == 'c');
  std::string c(t, 2);
  assert(c == "cd");
}
