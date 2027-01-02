#include <cassert>
#include <string>

int main()
{
  std::string t(120, 'a');
  t.insert(1, "0123456789");
}
