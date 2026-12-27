// #13442: ~A runs for the member of W<A> although a method of A names W<A>
// in its signature, which converts ~W<A> before ~A has a symbol.
#include <cassert>
int d;
template <typename T>
struct W
{
  T e;
  W() : e(1)
  {
  }
};
struct A
{
  A(int)
  {
  }
  void f(W<A> &)
  {
  }
  ~A()
  {
    d++;
  }
};
int main()
{
  {
    W<A> w;
  }
  assert(d == 1);
}
