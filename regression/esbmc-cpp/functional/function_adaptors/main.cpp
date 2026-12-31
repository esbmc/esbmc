#include <algorithm>
#include <cassert>
#include <functional>

bool odd(int x)
{
  return x % 2 != 0;
}

struct Account
{
  int balance;
  int get() const
  {
    return balance;
  }
  int plus(int x)
  {
    return balance + x;
  }
};

int main()
{
  int a[3] = {1, 5, 4};
  assert(std::count_if(a, a + 3, std::not1(std::ptr_fun(odd))) == 1);
  assert(std::count_if(a, a + 3, std::bind2nd(std::greater<int>(), 3)) == 2);
  assert(std::count_if(a, a + 3, std::bind1st(std::greater<int>(), 3)) == 1);
  assert(std::not2(std::less<int>())(3, 2));

  Account b = {3};
  assert(std::mem_fun(&Account::plus)(&b, 1) == 4);
  assert(std::mem_fun_ref(&Account::get)(b) == 3);
}
