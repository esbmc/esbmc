#include <cassert>
#include <any>

int main()
{
  std::any a = 3;
  std::any_cast<double>(a);
}
