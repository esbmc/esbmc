#include <cassert>
#include <string>

int main()
{
  std::string t("a\0c", 3);
  assert(t.substr(0, 3).size() != 3);
}
