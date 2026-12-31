#include <cassert>
#include <random>

int main()
{
  std::mt19937_64 g(1);
  g.seed(2);

  std::uniform_real_distribution<double> real(0, 1);
  double x = real(g);
  assert(x >= 0 && x < 1);

  std::uniform_int_distribution<long long> wide(-5, 5);
  long long y = wide(g);
  assert(y >= -5 && y <= 5);

  std::uniform_int_distribution<int> d;
  int z = d(g, std::uniform_int_distribution<int>::param_type(2, 3));
  assert(z == 2 || z == 3);

  std::default_random_engine e;
  assert(!std::bernoulli_distribution(0)(e));
  std::normal_distribution<double> n(1, 2);
  double v = n(e);
  assert(v == v && n.mean() == 1);
}
