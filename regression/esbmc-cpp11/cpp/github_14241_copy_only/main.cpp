#include <cassert>
#include <thread>
#include <type_traits>

int copies = 0;

struct no_move
{
  no_move()
  {
  }
  no_move(const no_move &)
  {
    ++copies;
  }
  no_move(no_move &&) = delete;
};

// Must not be moved: that would pick the template and break its static_assert.
struct greedy
{
  greedy()
  {
  }
  greedy(const greedy &)
  {
    ++copies;
  }
  template <class T>
  greedy(T &&)
  {
    static_assert(std::is_reference<T>::value, "constructed from an rvalue");
  }
};

void run(const no_move &, const greedy &)
{
}

int main()
{
  no_move n;
  const greedy g;
  std::thread(run, n, g).join();
  assert(copies == 2);
}
