#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string a("ab");
  char b[2];
  bool caught = false;
  try
  {
    a.copy(b, 1, 3);
  }
  catch (std::out_of_range &)
  {
    caught = true;
  }
  assert(caught);
}
