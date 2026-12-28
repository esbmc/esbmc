#include <assert.h>
#include <stdint.h>

struct __attribute__((packed)) packed
{
  char c;
  int x;
};

int main()
{
  struct packed s;
  assert((uintptr_t)&s % 4 == 0);
}
