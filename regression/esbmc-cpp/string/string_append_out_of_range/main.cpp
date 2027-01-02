#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string a("abc");
  std::string x("xy");
  bool caught = false;
  try
  {
    a.append(x, 3, 1);
  }
  catch (std::out_of_range &)
  {
    caught = true;
  }
  assert(caught);
  assert(a == "abc");
}
