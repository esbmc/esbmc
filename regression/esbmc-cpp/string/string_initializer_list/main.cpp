#include <cassert>
#include <string>

int main()
{
  std::string a{'d', 'e'};
  assert(a == "de");
  a.append({'\2', 'e'});
  assert(a.length() == 4 && a[2] == '\2' && a[3] == 'e');
  a.assign({'f', 'g'});
  assert(a == "fg");
  a.replace(a.begin(), a.end(), {'h', 'i'});
  assert(a == "hi");
  a += {'j', 'k'};
  assert(a == "hijk");
  std::string b{"xy"};
  assert(b == "xy");
  std::string c{};
  assert(c.empty());
}
