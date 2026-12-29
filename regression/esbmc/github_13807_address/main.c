#include <assert.h>

struct entry
{
  int off;
};
static const struct entry table[];
int a[];
int *p = &a[1];

int main(void)
{
  assert(table[1].off == 7);
  assert(a[1] == 9 && *p == 9);
}

static const struct entry table[] = {{3}, {7}};
int a[] = {8, 9};
