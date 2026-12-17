#include <cassert>
typedef int v4si __attribute__((vector_size(16)));
v4si splat(int n)
{
  v4si v = {n, n, n, n};
  return v;
}
v4si g(int n);
struct M
{
  v4si m;
  M(int n) : m(splat(n) == (n > 0 ? g(n - 1) : splat(n + 1)))
  {
  }
};
v4si g(int n)
{
  M x(n);
  return x.m;
}
int main()
{
  v4si r = g(1);
  assert(r[0] == -1);
  return 0;
}
