#include <cassert>
#include <cerrno>
#include <stdexcept>
#include <string>

int main()
{
  int n = 0;
  try
  {
    std::stoi("zz");
  }
  catch (const std::invalid_argument &)
  {
    ++n;
  }
  try
  {
    std::stoi("2147483648");
  }
  catch (const std::out_of_range &)
  {
    ++n;
  }
  try
  {
    std::stod("");
  }
  catch (const std::invalid_argument &)
  {
    ++n;
  }
  assert(n == 3);

  errno = 7;
  assert(std::stoi("2147483647") == 2147483647);
  assert(std::stol("-12") == -12);
  assert(errno == 7);
}
