// <vector> must not declare the overloads of abs at global scope.
#include <vector>
#include <cassert>

double abs(double x)
{
  return x < 0 ? -x : x;
}

int main()
{
  assert(abs(-0.5) == 0.5);
}
