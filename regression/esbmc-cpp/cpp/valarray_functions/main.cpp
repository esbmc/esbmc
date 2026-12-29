#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(-2, 2);
  assert(abs(a)[1] == 2);

  a.resize(3, 7);
  assert(a.size() == 3 && a[2] == 7);

  int sum = 0;
  for (int &value : a)
    sum += value--;
  assert(sum == 21 && a[0] == 6);

  std::valarray<double> zero(0.0, 2);
  assert(cos(zero)[1] == 1.0);
}
