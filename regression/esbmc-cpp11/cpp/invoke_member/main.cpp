#include <cassert>
#include <functional>
#include <type_traits>

struct Account
{
  int balance;
  int get(int x) const
  {
    return balance + x;
  }
};

int main()
{
  Account a = {3};
  assert(std::invoke(&Account::get, a, 1) == 4);
  std::invoke(&Account::balance, &a) = 5;
  assert(a.balance == 5);

  auto positive = [](int x) { return x > 0; };
  assert(std::not_fn(positive)(-1));

  static_assert(std::is_invocable_v<decltype(&Account::get), Account &, int>);
  static_assert(!std::is_invocable_v<decltype(&Account::get), Account &>);
}
