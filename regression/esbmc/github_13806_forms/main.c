#include <assert.h>

extern int x;
int y;
extern const int *const tab;

int main(void)
{
  assert(x == 42);
  assert(y == 7);
  assert(tab[1] == 5);
}

int x = (int){42};
int y = (int){7};
const int *const tab = (const int[]){4, 5};
