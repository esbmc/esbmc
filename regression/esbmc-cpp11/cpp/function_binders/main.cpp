#include <cassert>
#include <functional>

struct Account
{
  int balance;
  int get() const
  {
    return balance;
  }
  void add(int x)
  {
    balance += x;
  }
};

int sub(int a, int b)
{
  return a - b;
}

void inc(int &x)
{
  ++x;
}

int main()
{
  using namespace std::placeholders;

  assert(std::bind(sub, _2, _1)(1, 5) == 4);
  assert(std::bind(sub, std::bind(sub, _1, 1), 2)(9) == 6);

  int n = 0;
  std::bind(inc, n)();
  assert(n == 0);
  std::bind(inc, std::ref(n))();
  assert(n == 1);

  Account a = {3};
  std::bind(&Account::add, &a, _1)(4);
  assert(std::mem_fn(&Account::get)(a) == 7);
  assert(std::mem_fn(&Account::balance)(&a) == 7);
}
