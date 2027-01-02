#include <cassert>
#include <functional>
#include <memory>
#include <type_traits>

int subtract(int a, int b)
{
  return a - b;
}

struct Account
{
  int balance;
  int add(int amount)
  {
    return balance += amount;
  }
};

int take(std::unique_ptr<int> p, int n)
{
  return *p + n;
}

struct Kind
{
  int operator()(int &) { return 1; }
  int operator()(const int &) { return 2; }
  int operator()(int &&) { return 3; }
};

int main()
{
  assert(std::bind_front(subtract)(5, 3) == 2);
  assert(std::bind_front(subtract, 10)(4) == 6);
  assert(std::bind_front(subtract, 10, 1)() == 9);

  Account account{100};
  auto deposit = std::bind_front(&Account::add, &account);
  deposit(20);
  assert(account.balance == 120);

  // The arguments are copied unless they are wrapped.
  int n = 1;
  auto copied = std::bind_front([](int &x, int by) { return x += by; }, n);
  assert(copied(5) == 6 && copied(5) == 11 && n == 1);
  auto shared =
    std::bind_front([](int &x, int by) { return x += by; }, std::ref(n));
  shared(5);
  assert(n == 6);

  // A temporary passes them on as rvalues.
  assert(std::bind_front(take, std::make_unique<int>(7))(1) == 8);
  auto kind = std::bind_front(Kind(), 0);
  assert(kind() == 1);
  assert(std::move(kind)() == 3);
  static_assert(!std::is_invocable_v<decltype(copied), int *>);

  std::function<int(int)> f = std::bind_front(subtract, 3);
  assert(f(1) == 2);
}
