// glibc declares isnan(double) and isinf(double) at global scope.
#include <cmath>
#include <cassert>

using namespace std;

int main()
{
  double n = nan("");
  assert(isnan(n) && !isnan(1.0f) && !isnan(2.0L) && !isnan(3));
  assert(isinf(INFINITY) && !isinf(n) && !isinf(0.5));
  assert(!isgreaterequal(n, n) && islessgreater(1.0, 2.0f));
  assert(std::islessequal(1.0L, 1) && !std::isunordered(1, 2));
}
