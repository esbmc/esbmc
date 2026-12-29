#include <assert.h>

// other.c has other structs with these tags
struct s
{
  int a;
};

struct list
{
  struct s item;
  struct list *next;
};

int first_of_other(void);

int main(void)
{
  struct s x = {1};
  struct list l = {x, &l};
  assert(l.next->item.a == 1);
  assert(first_of_other() == 5);
}
