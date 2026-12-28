#include <assert.h>

struct entry
{
  int off;
};
static const struct entry table[];

int main(void)
{
  assert(table[1].off == 3);
}

static const struct entry table[] = {{3}, {7}};
