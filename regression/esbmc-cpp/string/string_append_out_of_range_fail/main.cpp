#include <stdexcept>
#include <string>

int main()
{
  std::string a("abc");
  std::string x("xy");
  try
  {
    a.append(x, 3, 1);
  }
  catch (std::out_of_range &)
  {
    __ESBMC_assert(0, "append threw out_of_range");
  }
}
